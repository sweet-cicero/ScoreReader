"""Turns the symbols of a page (scorereader.symbols) into music: pitches, voices, onsets, and MusicXML. No model is used.

- Pitch: the clef gives the note name of each pitch place, the key signature and the accidentals of the bar give
  its sharp or flat.
- Voices: on a staff of two parts, the upper part's stems go up and the lower part's stems go down. So a note with
  its stem up is voice 1 and a note with its stem down is voice 2. A head with both stems is in both voices.
- Onsets: notes that sound together stand in one column. Inside a bar, each column begins when the voices that
  sing in it are free. So one wrong length moves only the rest of its own bar.
"""
from __future__ import annotations

from collections import Counter, deque
import re
from fractions import Fraction
from math import lcm
from xml.sax.saxutils import escape

from .choir_voices import one_stem
from .dynamics import HAIRPINS, LEVELS, WORDS, word_text
from .markings import ACCIDENTALS, ACCIDENTAL_ALTERS, ARTICULATIONS, DIRECTIONS, ORNAMENTS

STEPS = 'CDEFGAB'
SEMITONES = [0, 2, 4, 5, 7, 9, 11]
SHARPS = [3, 0, 4, 1, 5, 2, 6]      # the note names that the sharps of a key signature raise, in their order: F C G D A E B
FLATS = [6, 2, 5, 1, 4, 0, 3]       # and the flats: B E A D G C F
MIDDLE = {'G': 34, 'G8vb': 27, 'F': 22, 'C': 28}   # the note on the middle line of each clef, as 7 * octave + name
TYPES = {Fraction(8): 'breve', Fraction(4): 'whole', Fraction(2): 'half', Fraction(1): 'quarter',
         Fraction(1, 2): 'eighth', Fraction(1, 4): '16th', Fraction(1, 8): '32nd'}
DIVISIONS = 24       # a quarter note has this many parts: a triplet's notes need thirds
TRIPLET = Fraction(2, 3)   # a note under a triplet's bracket has this share of its drawn length
ONE_LINE = 0.6       # the stems of two voices on one pitch, or a second apart, are one line: at most this far apart
ONE_LINE_BACK = (0.7, 0.3)   # ... or this far apart (in staff spaces), back to back: the first head at the left of its
#   stem, the second at the right of its own. A hand draws the two stems of such a pair a little apart, and one print
#   sets two voices that cross so. Not where the second note has a note of the other voice in its own column (within
#   the second value): it sounds with that note, and the stem before it is the note before. (None: off)
BESIDE = 1.8         # a whole note beside a note with a stem, on its pitch or a second from it, is at most this far from it
BESIDE_DOT = 2.6     # or this far, at the right of a note with a dot
BESIDE_OVER = (0.3, 2)   # a whole note of the upper voice begins with the lower voice's note that it stands before, at most
#                      the second number of steps over it, where the two heads stand over each other along the staff by
#                      the first number of staff spaces or more: a print sets the whole note where a head with a stem up
#                      would stand, at the left of the stem line that the lower voice's note hangs on, and notes that
#                      follow each other do not stand over each other. The lower note's stem goes down. (The first form
#                      asked only for the two heads over each other, and acted at 15 places of LitChoir's pages, each
#                      looked at: the one on a clean copy is this shape, and 14 on copies by hand were marks that are no
#                      whole notes, a worn head, a box of two beamed notes, a pencil ring, the letters of a heading:
#                      more than a third from the note beside them, under it, or beside a note whose stem goes up.
#                      A rule for one case.) (None: off)
ACROSS = 0.9         # the columns of two staves of a system are one column when they stand at most this far apart
AGREE = 2            # this many voices must agree on the length of a step before another voice's note is changed
AGREE_HOLLOW = True  # where as many voices say a half note as say a quarter note (AGREE or more each), the step is a
#                      half note: a copy fills the hole of a half note, and it opens no hole in a quarter note
SECOND_TOUCH = (0.2, 0.95)   # two voices a second apart with the lower voice at the left, the stems at the outer sides
#                    and heads that touch (at most this many staff spaces of paper between them) begin together. They
#                    are two whole heads side by side: their middles stand at least the second number apart (the
#                    slanted stroke of a hand that two voices share is one mark, read as two pieces). (None: off)
WHOLE_TWIN = (1.9, 0.45)  # two whole notes side by side, on one pitch or a second apart, are two voices that begin
#                    together: their middles at most the first number of staff spaces apart, and at most the second
#                    number of paper between their heads (or they touch). A print sets the whole notes of two voices in
#                    unison so, and one voice cannot hold two whole notes in one bar. (None: off)
ISON_LAST = True     # an ison mark past the last note of a staff that stands over the columns of that note's head is the
#                    mark of that note: a print sets the letter of the hymn's last note over its fermata, a little to
#                    the right. Elsewhere a mark past the last note holds from the next staff on. (A census of every
#                    mark that held() finds no later note for, on LitChoir's chant pages: one, pascha-hypakoe's last E,
#                    1.02 staff spaces right of its note. A rule for one case. False: off)
UNISON_LINE = True   # an ison in unison ("Un.") sings every note of the melody's line, also the notes with a stem down,
#                      which the staff reads as a second voice (False: only the notes of the first voice)
STACKED = 0.6        # two notes of one voice on two stems begin together when their heads are at most this many staff
#                      spaces apart (a third voice on a staff: the basses in octaves under the tenors, a part that divides
#                      with a stem for each note); a note that follows another stands a head's width or more after it
#                      (0: off)
STACKED_NEAR = (1.3, 0.3, 2, 0.85, 0.8)   # ... and where a small note stands over a chord, set to the left with a stem of
#                      its own, so that the chord's upper head stands in the place of its stem: the middles at most
#                      this many staff spaces apart, at most this much paper between the boxes of the two heads, the
#                      small note at most this many places higher, both heads filled, and the small head at most the
#                      fourth number times as wide as the other and the fifth number of staff spaces wide or more
#                      (a piece of a head is narrower). Notes that follow each other in print leave 0.4 staff spaces
#                      of paper or more. A rule for one engraving: without the small head, two marks of one head
#                      and a sign beside a head were made chords. (None: off)
SPAN_VOTE = True     # a note that reaches over several steps votes too: where all of its steps but one are sure, it says
#                      that the last one is the rest of its length. With the voices of that step AGREE or more must say
#                      the same, and more than say anything else. A long note in one voice is a witness for the short
#                      notes of another. (False: only the voices that move together vote)
SPAN_SIDE = True     # ... but it only takes a side: the length that it says for the step is one that a voice of that step
#                      says too. Its other steps can be wrong, and then what is left of it is no length of the step; and
#                      on a staff with one line of melody the stems go up and down with the height, each direction
#                      reads as a voice, and a note with its stem down seems to last until the next stem down
#                      (False: it can say a length that no voice of the step says)
SPAN_SUM = True      # and where several of its steps are open, each with one length said, and these lengths with the
#                      sure steps make its own length, it says each of them too (False: off)
REST_SPAN = (0.75, 1.0)   # a note with a rest of its staff after it (the rest's middle this many staff spaces or more past
#                           the note and before the next note of its voice) is shorter than the way to that next note.
#                           It still votes on its step: the voices that begin together and rest together are as long
#                           as each other. But a length that fewer than AGREE voices without a rest say is the length
#                           of the resting voices, not of the step: it makes no note without a rest shorter (that
#                           voice sings on while the others rest), it can make one longer (its own rest was not
#                           found), and it is no part of the sum of a long note (see SPAN_VOTE). A note with a rest
#                           after it is made longer only by such a length, and it is no witness over several steps.
#                           On a staff of two voices a rest that stands this many staff spaces or more over the
#                           middle line is the upper voice's alone, and one as far under it the lower voice's
#                           (None: the rests are not looked at)
BAR_FULL = (0.5, 4)  # the bars of a page whose steps are all sure each have a sum. Where this share of them or more, and
#                      this many at least, have the same sum, a bar with one open step is as long as they are: the open
#                      step is what is left of that sum, when a voice of the step says that length (None: off)
BAR_KEEP = True      # and the last note of a voice in its bar that ends where such a full bar ends is not made shorter by
#                      the steps under it: the other voices rest at the end of the bar. A whole note has no stem to
#                      show its voice, and is kept whatever follows it on its staff (False: off)
BAR_OVER = 0.75      # a bar whose steps are all sure and that is longer than the full bar of its page: where one step
#                      alone has a voice that says another length, and the bar is full with that length, the step is
#                      as long as that voice says. Only on a page whose bars keep their length: this share of its
#                      sure bars or more are full bars (a page whose bars change their length has true long bars;
#                      None: off)
SPAN_CUT = False     # a note over several sure steps that add up to less than the note was made as short as they are.
#                      Counted against the typed hymns that is wrong more often than right: a voice between has a
#                      wrong length, or a rest that is not read (True: as it was; a note over one step is still cut)
CHORD_ONE = 2        # the heads of a chord on one stem are as long as each other: where the steps under them are sure
#                      and the shortest of them is as long as the steps, a head of its kind (hollow or filled) that
#                      was read up to this many times as long (a dot that is none, a missed flag) is as long too
#                      (0: off)
CHORD_DOT = True     # ... but a head with a dot that is sure (symbols.DOT_SURE) keeps its dot: one print sets a dotted half
#                      note of a third voice on the stem of the other voice's half note, with its one dot (False: off)
SLIT_SPAN = 2        # a quarter note (with a dot or without) whose head on a line holds a speck of paper where the slit
#                      of a half note lies (symbols.SLIT_ONE), and whose voice goes on only after several steps: where
#                      every one of these steps has a voice that says its length, and the lengths that most voices say
#                      add up to this many times the note's length or more, the note is a half note whose slit the
#                      print closed (0: off)
COLUMN = 0.75        # two notes of two voices sound together when their heads are at most this many staff spaces apart
WHOLE_PAIR = True    # two whole notes one over the other, with no note with a stem beside them and no third head in
#                      their column, are the two voices of the staff (the upper one voice 1): each votes on its length


def key_alters(key: int) -> dict[int, int]:
    """The sharp or flat that a key signature gives each note name: key > 0 counts sharps, key < 0 flats."""
    alters = {}
    for name in (SHARPS[:key] if key > 0 else FLATS[:-key] if key < 0 else []):
        alters[name] = 1 if key > 0 else -1
    return alters


def pitch_of(place: int, clef: str, alter: int) -> tuple[str, int, int, int]:
    """(step, alter, octave, midi) of a pitch place under a clef."""
    diatonic = MIDDLE[clef] + place
    octave, name = divmod(diatonic, 7)
    return STEPS[name], alter, octave, 12 * (octave + 1) + SEMITONES[name] + alter


def grace_alter(bar: dict, place: int, x: float, default: int) -> int:
    """Use the last printed accidental at the same pitch in this bar."""
    # A tie across the barline can change one note without changing the rest of the bar.
    earlier = (n for group in ('notes', 'graces') for n in bar.get(group, ())
               if n.get('accidental') and n.get('place') == place and n['x'] < x)
    previous = max(earlier, key=lambda n: n['x'], default=None)
    return previous['alter'] if previous else default


def length_of(head: dict, tails: int) -> Fraction:
    """The length of a note in quarter notes, from its head, its stem, its flags or beams and its dot."""
    if head.get('breve') and not head['stems']:
        base = Fraction(8)
    elif head['hollow']:
        base = Fraction(2) if (head['stems'] or head.get('half_stemless')) else Fraction(4)
    else:
        base = Fraction(1) / (2 ** tails)
    if head.get('dot') and head.get('dots') == 2:
        return base * Fraction(7, 4)      # two dots (symbols.DOT_TWO)
    return base * Fraction(3, 2) if head.get('dot') else base

LETTER = re.compile(r'^([A-G])([b♭#♯]?)([↓↑]?)$')
UNISON = re.compile(r'^(Un(is)?\.?|un(is)?\.)$')


def letter_mark(text: str, x: float, clef: str) -> dict | None:
    """The ison mark that a word over a chant staff stands for: the name of a note ("E", "Bb", "G↓": an octave
    lower), or "Un." where the ison sings in unison with the melody. An event as staff_columns() gives it, with
    'unison' for the second kind; None when the word is no such mark. The note lies in the octave from the C under
    the middle of a treble staff upward (C4 to B4), where the typed hymns have their ison; under a bass clef or a
    treble clef with an 8 in the octave under that."""
    if UNISON.match(text):
        return {'x': x, 'place': 0, 'voice': 1, 'head': {'hollow': True, 'stems': [], 'cx': x, 'letter': text},
                'length': Fraction(4), 'stem_x': None, 'unison': True}
    found = LETTER.match(text)
    if not found:
        return None
    octave = (4 if clef == 'G' else 3) + {'↓': -1, '↑': 1}.get(found.group(3), 0)
    place = 7 * octave + STEPS.index(found.group(1)) - MIDDLE[clef]
    head = {'hollow': True, 'stems': [], 'cx': x, 'place': place, 'letter': text}
    if found.group(2):
        head['sign'] = -1 if found.group(2) in 'b♭' else 1
    return {'x': x, 'place': place, 'voice': 1, 'head': head, 'length': Fraction(4), 'stem_x': None}


def held(melody: list[list[dict]], marks: list[list[dict]], pitch, gap: float, state: dict) -> list[list[dict]]:
    """The ison in time with the melody: for each bar of the melody, the notes that the ison holds in it.

    An ison mark holds from the melody's note that it stands at until the next mark, over the bar lines and the
    ends of the lines: it is written as one note in each bar, tied to the next. Before the first mark of a page the
    ison is silent. After a mark of unison the ison sings the melody's notes. `pitch` makes the note of a mark;
    `state` carries the mark that holds from one line to the next."""
    out = []
    for notes, found in zip(melody, marks):
        length = max((note['onset'] + note['length'] for note in notes), default=Fraction(0))
        cuts = []
        for event in sorted(found, key=lambda event: event['x']):
            ex = float(event['x'])
            later = [note['onset'] for note in notes if note['x'] >= ex - 0.6 * gap]
            # If the nearest note sits slightly left of the floating letter (0.6..1.35 * sp)
            # while the next note to the right is > 2x farther away, snap to that closer note.
            if notes:
                left_cands = [note for note in notes if ex - 1.35 * gap <= note['x'] < ex - 0.6 * gap]
                if left_cands:
                    near_l = max(left_cands, key=lambda n: n['x'])
                    right_cands = [note for note in notes if note['x'] >= ex - 0.6 * gap]
                    dl = ex - float(near_l['x'])
                    dr = min((float(n['x']) - ex for n in right_cands), default=float('inf'))
                    if dr >= 2.2 * dl:
                        later = [near_l['onset']]
            if not later and ISON_LAST and notes is melody[-1] and event.get('head'):
                ex0 = event['head'].get('x0', event['x'])
                later = [note['onset'] for note in notes if note.get('head') and note['head'].get('x1', note['x']) >= ex0]
            cuts.append((min(later) if later else length, event))
        bar, at = [], Fraction(0)
        for onset, event in cuts + [(length, None)]:
            if onset > at and state.get('unison'):
                free = at
                melody_notes = [note for note in notes if not note.get('rest')]
                for note in sorted(melody_notes, key=lambda note: (note['onset'], note['voice'])):
                    if UNISON_LINE:
                        # The melody is one line, but its stems go up and down with its height, and a stem down
                        # reads as a second voice: the ison sings each note that begins when the last one has ended.
                        if not (at <= note['onset'] < onset and note['onset'] >= free):
                            continue
                        free = note['onset'] + note['length']
                    elif not (at <= note['onset'] < onset and note['voice'] == min(other['voice'] for other in melody_notes)):
                        continue
                    bar.append({key: value for key, value in dict(note, tie_start=False, tie_stop=False, slur_start=False, slur_stop=False).items()
                                if key not in ('lyric', 'lyrics', 'syllabic')})
            elif onset > at and state.get('note') is not None:
                piece = dict(state['note'], onset=at, length=onset - at, tie_stop=state.get('last') is not None, tie_start=False)
                # A held pitch can cross several bars. Each printed cue supplies its sign only once.
                state['note'].pop('accidental', None)
                state['note'].pop('parentheses', None)
                if state.get('last') is not None:
                    state['last']['tie_start'] = True
                bar.append(piece)
                state['last'] = piece
            at = max(at, onset)
            if event is not None:
                # A written second voice replaces the held ison from this attack.
                if event.get('stop_ison'):
                    state.clear()
                    continue
                new_unison = bool(event.get('unison'))
                new_note = None if new_unison else pitch(event)
                same_pitch = (
                    not new_unison and not state.get('unison')
                    and state.get('note') is not None and new_note is not None
                    and new_note['midi'] == state['note']['midi']
                )
                state['unison'] = new_unison
                if not same_pitch:
                    state['note'], state['last'] = new_note, None
                elif 'accidental' in new_note:
                    # Keep the tie when the next system repeats the sign at the same pitch.
                    state['note'] = new_note
        out.append(bar)
    return out


def _opposite_stems(head: dict, space: float) -> bool:
    """Check for two long stems on opposite sides of the same notehead."""
    stems = head.get('stems') or ()
    if len(stems) != 2 or any(s.get('lost') or s.get('slim', 0) < 1.8 * space for s in stems):
        return False
    left, right = sorted(stems, key=lambda s: s['x'])
    return (left['direction'] == 'down' and right['direction'] == 'up'
            and left['x'] < head['cx'] < right['x']
            and 0.65 * space <= right['x'] - left['x'] <= 1.45 * space)


def has_unison_stems(head: dict, space: float, staff_heads: list[dict] | None = None) -> bool:
    """Require a second unison on the staff. A bracket above a note can look like a stem."""
    return _opposite_stems(head, space) and any(
        abs(other['cx'] - head['cx']) >= space and _opposite_stems(other, space)
        for other in staff_heads or ()
    )


def rest_gap_start(notes: list[dict], block: dict, voice: int, begin: Fraction, until: Fraction) -> Fraction:
    """Keep an explicit rest before a block rest in the same voice."""
    if block.get('kind') != 'block' or block.get('length') != 2 or not block.get('sits') or block.get('hangs'):
        return begin
    cursor = begin
    for note in notes:
        if (note.get('rest') and note['voice'] == voice and note['onset'] == cursor
                and note['length'] > 0 and note.get('x') is not None and note['x'] < block['x0']):
            cursor += note['length']
    return cursor if until - cursor == 2 else begin


def _choral_pairs(bar: list[dict]) -> None:
    """Recover a lower voice that shares one upstem between two split chords."""
    if len(bar) < 6 or any(n.get('rest') or n.get('midi') is None for n in bar):
        return
    columns = {}
    for note in bar:
        columns.setdefault(note['onset'], []).append(note)
    groups = [sorted(columns[t], key=lambda n: -n['midi']) for t in sorted(columns)]
    for prev, pair, after in zip(groups, groups[1:], groups[2:]):
        if any(len(group) != 2 for group in (prev, pair, after)):
            continue
        if [n['voice'] for n in prev + pair + after] != [1, 2, 1, 1, 1, 2]:
            continue
        upper, lower = pair
        if (upper['midi'] <= lower['midi'] or prev[1]['midi'] != lower['midi']
                or any(n['onset'] + n['length'] != lower['onset'] for n in prev)
                or any(n['onset'] + n['length'] != after[0]['onset'] for n in pair)
                or any(n.get('tie_start') or n.get('tie_stop') for n in pair)):
            continue
        stems = [(n.get('head') or {}).get('stems', ()) for n in pair]
        if (any(len(st) != 1 or st[0]['direction'] != 'up' for st in stems)
                or stems[0][0]['x'] != stems[1][0]['x']
                or not all(any(s['direction'] == 'down' for s in (n.get('head') or {}).get('stems', ()))
                           for n in (prev[1], after[1]))):
            continue
        if lower.get('slur_stop'):
            continue
        if lower.get('slur_start'):
            # A slur on the shared stem must have one matching endpoint in the upper voice.
            ends = [n for n in bar if n.get('slur_stop')]
            if (len(ends) != 1 or ends[0]['voice'] != 1 or ends[0]['onset'] <= upper['onset']
                    or ends[0]['midi'] != upper['midi']
                    or any(n is not lower and n.get('slur_start') for n in bar)):
                continue
            upper['slur_start'] = True
            lower['slur_start'] = False
        elif prev[0]['midi'] != upper['midi'] or after[1]['midi'] != lower['midi']:
            continue
        lower['voice'] = 2


def _slur_over_barline(notes: list[dict]) -> bool:
    """Check for a slur that connects two bars of one melody across a voice change."""
    split = next((i for i, n in enumerate(notes) if n['voice'] == 1), None)
    if (not split or notes[split]['onset'] != 0
            or any(n['voice'] != 2 for n in notes[:split]) or any(n['voice'] != 1 for n in notes[split:])
            or any(len((n.get('head') or {}).get('stems', ())) != 1 for n in notes)):
        return False
    # A slur that ends before the barline cannot connect the two voices.
    left = next((n for n in reversed(notes[:split]) if n.get('slur_start') or n.get('slur_stop')), {})
    right = next((n for n in notes[split:] if n.get('slur_start') or n.get('slur_stop')), {})
    return bool(left.get('slur_start') and right.get('slur_stop'))


def _shared_octave(group: list[dict], voice: int) -> bool:
    """Check the two notes of one octave on a shared stem."""
    if (len(group) != 2 or any(n.get('rest') or n['voice'] != voice or n.get('midi') is None for n in group)
            or abs(group[0]['midi'] - group[1]['midi']) != 12 or group[0]['length'] != group[1]['length']):
        return False
    stems = [(n.get('head') or {}).get('stems', ()) for n in group]
    if any(len(ss) != 1 or ss[0].get('direction') != ('up' if voice == 1 else 'down') for ss in stems):
        return False
    a, b = stems[0][0], stems[1][0]
    space = (group[0]['head'].get('staff_ref') or {}).get('space', 0)
    return (a.get('end') is not None and a['end'] == b.get('end')
            and a.get('x') is not None and b.get('x') is not None and abs(a['x'] - b['x']) <= 0.2 * space)


def _opening_octaves(bars: list[list[dict]]) -> None:
    """Keep a tied opening octave in the voice of the following octave."""
    if len(bars) < 2 or len(bars[0]) != 2 or len(bars[1]) < 4:
        return
    start, stop = bars[0], bars[1][:2]
    if (not all(n.get('tie_start') and not n.get('tie_stop') for n in start)
            or not all(n.get('tie_stop') and not n.get('tie_start') for n in stop)
            or any(n['onset'] != 0 for n in start + stop)
            or not _shared_octave(start, 2) or not _shared_octave(stop, 2)
            or {n['midi'] for n in start} != {n['midi'] for n in stop}):
        return
    following = [n for n in bars[1] if n['onset'] == stop[0]['length']]
    if not _shared_octave(following, 1):
        return
    for n in start + stop:
        n['voice'] = 1


def _down_melody(bar: list[dict], beats: Fraction) -> bool:
    current = 0
    for n in bar:
        stems = (n.get('head') or {}).get('stems', ())
        if (len(stems) != 1 or stems[0]['direction'] != 'down' or n.get('rest') or n.get('tie_start') or n.get('tie_stop')
                or n['onset'] != current or n['voice'] != 2 or n.get('place', -1) < 0):
            return False
        current += n['length']
    return current == beats and len(bar) >= 2


def _choral_passages(bars: list[list[dict]]) -> None:
    """Keep a single choral melody in voice 1 between divided passages."""
    # Both voices rest. They return to the same pitch after a single line of repeated notes.
    for before, bar, after in zip(bars, bars[1:], bars[2:]):
        if len(before) < 2 or len(after) < 2:
            continue
        rests = before[-2:]
        if not (all(n.get('rest') for n in rests) and {n['voice'] for n in rests} == {1, 2}
                and rests[0]['onset'] == rests[1]['onset'] and rests[0]['length'] == rests[1]['length']):
            continue
        if not _down_melody(bar, rests[0]['onset'] + rests[0]['length']):
            continue
        unison = [n for n in after if n['onset'] == 0]
        if (bar[0].get('midi') is not None and {n['voice'] for n in unison} == {1, 2} and len(unison) == 2
                and all(n.get('midi') == bar[0]['midi'] for n in bar + unison)):
            for n in bar:
                n['voice'] = 1
    # A single melody can also connect a whole chord to a final whole note or chord.
    if len(bars) < 3 or len(bars[0]) != 2 or len(bars[-1]) not in (1, 2):
        return
    if ({n['voice'] for n in bars[0]} != {1, 2}
            or any(n.get('rest') or n.get('tie_start') or n.get('tie_stop') or n['length'] != 4 or n['onset']
                   for n in bars[0] + bars[-1])):
        return
    if all(_down_melody(bar, 4) for bar in bars[1:-1]):
        for bar in bars[1:-1]:
            for n in bar:
                n['voice'] = 1


def _repeated_quarters(bar: list[dict]) -> None:
    """Keep both voices when the last repeated chord loses its upper stem."""
    if not 6 <= len(bar) <= 8:
        return
    notes = [n for n in bar if not n.get('rest')]
    if len(notes) != 6 or any(n.get('rest') and n['onset'] < 3 for n in bar):
        return
    if any(n.get('midi') is None or n['length'] != 1 or n.get('tie_start') or n.get('tie_stop')
           or n.get('slur_start') or n.get('slur_stop') for n in notes):
        return
    notes.sort(key=lambda n: (n['onset'], -n['midi']))
    if ([n['onset'] for n in notes] != [0, 0, 1, 1, 2, 2]
            or [n['voice'] for n in notes] != [1, 2, 1, 2, 2, 2]
            or notes[0]['midi'] <= notes[1]['midi']
            or [n['midi'] for n in notes] != [notes[0]['midi'], notes[1]['midi']] * 3):
        return
    groups = [(n.get('head') or {}).get('stems', ()) for n in notes]
    if any(len(group) != 1 for group in groups):
        return
    stems = [group[0] for group in groups]
    if [s['direction'] for s in stems] != ['up', 'down', 'up', 'down', 'down', 'down']:
        return
    a, b = stems[-2:]
    if a.get('x') is not None and a['x'] == b.get('x') and a.get('end') is not None and a['end'] == b.get('end'):
        notes[-2]['voice'] = 1


def _paired_quarters(bar: list[dict]) -> None:
    """Keep the upper voice when the scan assigns one downstem to both notes."""
    if len(bar) != 4 or any(
            n.get('rest') or n.get('midi') is None or n.get('place') is None or n['length'] != 1
            or n.get('tie_start') or n.get('tie_stop') or n.get('slur_start') or n.get('slur_stop')
            for n in bar):
        return
    notes = sorted(bar, key=lambda n: (n['onset'], -n['midi']))
    if [n['onset'] for n in notes] != [0, 0, 1, 1]:
        return
    if notes[0]['voice'] == 1:
        notes = notes[2:] + notes[:2]
    upper, lower, other, bass = notes
    if ([n['voice'] for n in notes] != [2, 2, 1, 2] or lower['midi'] != bass['midi']
            or min(upper['midi'], other['midi']) <= lower['midi']
            or abs(upper['place'] - other['place']) != 1):
        return
    groups = [(n.get('head') or {}).get('stems', ()) for n in notes]
    if any(len(group) != 1 for group in groups):
        return
    stems = [group[0] for group in groups]
    if [s['direction'] for s in stems] != ['down', 'down', 'up', 'down']:
        return
    # Only the lower head has an independent stem measurement.
    a, b = stems[:2]
    if (not a.get('slim') and b.get('slim') and a['x'] == b['x']
            and a.get('end') is not None and b.get('end') is not None and abs(a['end'] - b['end']) <= 1):
        upper['voice'] = 1


def centered_entry(bars: list[list[dict]], rests: list[dict], index: int, space: float) -> None:
    """Use the first voice for a single entry after a centered rest on a divided staff."""
    own = [r for r in rests if r['staff'] == index and r.get('middle') is not None]
    # Check that the engraving separates rests vertically when both voices are present.
    if not any(a['middle'] < -1 and b['middle'] > 1 and abs(a['x'] - b['x']) < 0.25 * space
               for a in own for b in own):
        return
    for bar in bars:
        if len(bar) != 2:
            continue
        rest, note = bar
        if (not rest.get('rest') or note.get('rest') or rest['voice'] != 2 or note['voice'] != 2
                or rest['onset'] != 0 or note['onset'] != rest['length']
                or any(note.get(k) for k in ('tie_start', 'tie_stop', 'slur_start', 'slur_stop'))):
            continue
        near = [r for r in own if abs(r['x'] - rest['x']) <= 0.15 * space]
        if len(near) == 1 and abs(near[0]['middle']) <= 0.45:
            rest['voice'] = note['voice'] = 1


def normalize_choral_voice(bars: list[list[dict]], slot: int, width: int) -> None:
    """Keep paired voices and single melodies consistent on choral staves."""
    if width == 2 and slot == 0:
        for bar in bars:
            _paired_quarters(bar)
            _repeated_quarters(bar)
    if width >= 3 and slot == 0:
        for bar in bars:
            _choral_pairs(bar)
    # Later systems can contain divisi even when this staff has one melody.
    if width < 4 or slot >= 4:
        return
    _opening_octaves(bars)
    _choral_passages(bars)
    notes = []
    lower_only = True
    lower_rest = False
    for bar in bars:
        end = 0
        for event in bar:
            if event['onset'] != end:
                return
            lower_only &= event['voice'] == 2
            end += event['length']
            if event.get('rest'):
                lower_rest |= event['voice'] == 2
                continue
            if event.get('tie_start') or event.get('tie_stop'):
                return
            notes.append(event)
    if len(notes) < 2 or notes[0].get('slur_stop') or notes[-1].get('slur_start'):
        return
    # A staccato line can change stem direction when the melody crosses the middle staff line.
    if len(notes) == sum(map(len, bars)) and sum(bool((n.get('head') or {}).get('staccato_stem')) for n in notes) >= 2:
        for note in notes:
            note['voice'] = 1
        return
    if lower_only:
        if any(note['place'] < 0 for note in notes):
            return
    elif len(notes) != sum(map(len, bars)) or not _slur_over_barline(notes):
        # A single downstem can start a slur into voice 1 without a second melody.
        first, second = notes[:2]
        if (lower_rest or len(notes) < 3 or first['voice'] != 2 or first['place'] < 0
                or not first.get('slur_start') or not second.get('slur_stop')
                or second['onset'] != first['onset'] + first['length']
                or any(note['voice'] != 1 for note in notes[1:])):
            return
    for bar in bars:
        for event in bar:
            event['voice'] = 1


def _lower_chord_continues(previous: list[dict], whole: list[dict]) -> bool:
    """Check whether a pair on one lower stem moves by step into a stemless chord."""
    if len(previous) != 3 or len(whole) != 3 or any(e.get('rest') for e in previous):
        return False
    if any(e['head'].get('tie_stop') or e['head'].get('tie_start') for e in previous + whole):
        return False
    prior = sorted(previous, key=lambda e: -e['place'])
    if [e['voice'] for e in prior] != [1, 2, 2] or len({e['length'] for e in prior}) != 1:
        return False
    if any(e['stem_x'] is None or len(e['head']['stems']) != 1 for e in prior):
        return False
    if [e['head']['stems'][0]['direction'] for e in prior] != ['up', 'down', 'down']:
        return False
    if prior[1]['stem_x'] != prior[2]['stem_x'] or prior[0]['stem_x'] == prior[1]['stem_x']:
        return False
    # Both lower notes move together. The top voice moves in the opposite direction.
    high, middle, low = (new['place'] - old['place'] for old, new in zip(prior, whole))
    return (abs(low) == 1 and middle == low and high == -low
            and whole[0]['place'] > whole[1]['place'] > whole[2]['place'])


def meter_change_bar(cx: float, edges: list[float], note_xs: list[float], space: float) -> int:
    """Find the first bar of a new meter. The time signature can overlap the barline."""
    m_idx = sum(1 for x in edges if x < cx)
    if m_idx < len(edges):
        next_bx = edges[m_idx]
        prev_bx = edges[m_idx - 1] if m_idx > 0 else -1e9
        if (next_bx - cx <= 1.25 * space and cx - prev_bx >= 3.0 * space
                and not any(cx < nx < next_bx for nx in note_xs)):
            m_idx += 1
    return m_idx


def _opening_unison(measure: list[dict], space: float) -> bool:
    """Check a quarter beside a longer note on the same pitch at the start of the bar."""
    if len(measure) < 5:
        return False
    upper, lower = measure[:2]
    if (upper['voice'] != 1 or lower['voice'] != 2 or upper['place'] != lower['place']
            or upper['length'] != 1 or lower['length'] not in (2, 3)
            or upper['stem_x'] is None or lower['stem_x'] is None
            or not upper['x'] < upper['stem_x'] < lower['stem_x'] < lower['x']
            or lower['stem_x'] - upper['stem_x'] > space or lower['x'] - upper['x'] > 2.1 * space):
        return False
    # The upper quarters must fill the duration of the lower note before both voices enter again.
    end = 1 + int(lower['length'])
    run = measure[2:end]
    if (len(measure) < end + 2 or run[0]['x'] - lower['x'] < 1.6 * space
            or any(n['voice'] != 1 or n['length'] != 1 or n['stem_x'] is None for n in run)):
        return False
    following = [n for n in measure[end:] if n['x'] - measure[end]['x'] < COLUMN * space and not n.get('rest')]
    return {n['voice'] for n in following} == {1, 2}


def _melody_duration(columns: list[list[dict]]) -> Fraction:
    """Count the duration of a chord on one stem only once."""
    total = Fraction(0)
    for column in columns:
        if len(column) > 1 and one_stem(column) and len({ev['length'] for ev in column}) == 1:
            total += column[0]['length']
        else:
            total += sum(ev['length'] for ev in column)
    return total


def staff_columns(staff: dict, heads: list[dict], bars: list[float], space: float,
                  rests: list[dict] | None = None, bar_beats: Fraction | None = None,
                  meter_changes: list[tuple[float, tuple[int, int, str | None]]] | None = None) -> list[list[list[dict]]]:
    """The notes and optional rests of a staff in bars and columns: each event has 'x', 'place', 'voice', 'head',
    'length', 'stem_x', and optional 'rest'. The events of a column begin together."""
    events = []
    for head in heads:
        place = int(round(head['place']))
        voices = sorted({1 if stem['direction'] == 'up' else 2 for stem in head['stems']}) or [1]
        for voice in voices:
            stem = next((s for s in head['stems'] if (s['direction'] == 'up') == (voice == 1)), None)
            length = length_of(head, head['tails'].get(stem['direction'], 0) if stem else 0)
            if (stem['direction'] if stem else '') in head.get('triplet', ()):
                length *= TRIPLET
            if len(voices) == 1:
                voice = head.get('beam_voice', voice)
            events.append({'x': head['cx'], 'place': place, 'voice': voice, 'head': head, 'length': length,
                           'stem_x': stem['x'] if stem else None})
    for rest in rests or []:
        voices = rest.get('voices') or ([rest['voice']] if rest.get('voice') in (1, 2) else [1])
        for voice in voices:
            events.append({'x': float(rest['x']), 'place': 0, 'voice': voice, 'head': {},
                           'length': Fraction(rest['length']), 'stem_x': None, 'rest': True})
    events.sort(key=lambda event: event['x'])
    edges = [x for x in sorted(bars) if staff['x0'] + 2 * space < x < staff['x1'] - space]
    # A note without a stem (a whole note) under, over or beside a note with a stem is the other voice's note, and
    # the two begin together. Two voices on one pitch, or a second apart, stand side by side: the whole note at the
    # right, after the dot of the other note.
    for event in events:
        if event.get('rest') or event['stem_x'] is not None:
            continue
        near = []
        for other in events:
            if other.get('rest') or other['stem_x'] is None:
                continue
            if any(min(event['x'], other['x']) < bx < max(event['x'], other['x']) for bx in edges):
                continue
            ahead, apart = (event['x'] - other['x']) / space, abs(other['place'] - event['place'])
            reach = BESIDE_DOT if other['head'].get('dot') else BESIDE
            over = BESIDE_OVER is not None and other['voice'] == 2 and -BESIDE <= ahead < 0 \
                and 0 < event['place'] - other['place'] <= BESIDE_OVER[1] \
                and event['head']['x1'] - other['head']['x0'] >= BESIDE_OVER[0] * space
            if abs(ahead) <= COLUMN or (apart <= 1 and -BESIDE <= ahead <= reach) or over:
                near.append((abs(ahead), other))
        if near:
            partner = min(near, key=lambda item: item[0])[1]
            event['voice'] = 3 - partner['voice']
            event['partner'] = partner
    if WHOLE_PAIR:
        lone = [event for event in events if event['stem_x'] is None and 'partner' not in event and event['length'] >= 4]
        for event in lone:
            column = [other for other in lone if abs(other['x'] - event['x']) <= COLUMN * space]
            if len(column) == 2 and column[0]['place'] != column[1]['place']:
                event['voice'] = 1 if event['place'] == max(other['place'] for other in column) else 2
    measures = [[] for _ in range(len(edges) + 1)]
    for event in events:
        measures[sum(1 for x in edges if x < event['x'])].append(event)
    changes = {}
    if meter_changes:
        note_xs = [event['x'] for event in events if not event.get('rest')]
        for cx, meter in meter_changes:
            if meter and meter[1]:
                changes[meter_change_bar(cx, edges, note_xs, space)] = Fraction(meter[0] * 4, meter[1])
    out = []
    # Apply meter changes before we skip empty measures. Keep the meter for each set of columns.
    targets = []
    for slot, measure in enumerate(measures):
        bar_beats = changes.get(slot, bar_beats)
        if not measure:
            continue
        targets.append(bar_beats)
        # Columns: notes of two voices that stand at the same place along the staff, and the heads on one stem.
        columns = []
        for event in measure:
            for column in reversed(columns[-2:]):
                if event.get('rest'):
                    # Group simultaneous rests of different voices into one column, never with notes of the same voice.
                    if all(other.get('rest') and other['voice'] != event['voice'] for other in column) \
                            and abs(column[0]['x'] - event['x']) <= COLUMN * space:
                        column.append(event)
                        break
                    continue
                if any(other.get('rest') for other in column):
                    continue
                same_head = any(not other.get('rest') and other['head'] is event['head'] for other in column)
                # Opposing flags can displace a dotted chord beyond the usual column width.
                paired = event['head'].get('paired_attack')
                same_attack = paired is not None and all(other['head'].get('paired_attack') == paired for other in column)
                if len(column) == 1 and event is measure[1] and _opening_unison(measure, space):
                    same_attack = True
                same_stem = any(other['voice'] == event['voice'] and other['stem_x'] is not None
                                and event['stem_x'] is not None and abs(other['stem_x'] - event['stem_x']) <= 0.3 * space
                                for other in column)
                other_voice = all(other['voice'] != event['voice'] for other in column) and (
                    abs(column[0]['x'] - event['x']) <= COLUMN * space
                    or (
                        not event['head'].get('crisp_page')
                        and abs(column[0]['x'] - event['x']) <= 0.92 * space
                        and all(abs(other['place'] - event['place']) >= 5 for other in column)
                        and not any(
                            third is not event and third['voice'] == column[0]['voice']
                            and third['x'] > column[0]['x']
                            and abs(third['x'] - event['x']) <= 0.72 * space
                            for third in measure
                        )
                    )
                )
                # Two voices on one note, or a second apart, stand side by side with their stems on one line.
                one_line = all(other['voice'] != event['voice'] for other in column) and event['stem_x'] is not None \
                    and any(other['stem_x'] is not None and (
                        abs(other['stem_x'] - event['stem_x']) <= ONE_LINE * space
                        or ONE_LINE_BACK is not None and abs(other['stem_x'] - event['stem_x']) <= ONE_LINE_BACK[0] * space
                        and other['x'] < other['stem_x'] < event['stem_x'] < event['x']
                        and not any(third is not event and third['voice'] != event['voice']
                                    and all(third is not one for one in column)
                                    and abs(third['x'] - event['x']) <= ONE_LINE_BACK[1] * space for third in measure))
                            for other in column)
                whole_bar_pair = (len(measure) == 2 and event['stem_x'] is None and event['length'] >= 4
                                  and len(column) == 1 and column[0]['stem_x'] is None and column[0]['length'] >= 4
                                  and column[0]['place'] != event['place']
                                  and abs(column[0]['x'] - event['x']) <= (
                                      3.0 if (bar_beats is not None and bar_beats <= Fraction(4)) else 1.2) * space)
                stemless = event['stem_x'] is None and all(other['stem_x'] is None for other in column) \
                    and (abs(column[0]['x'] - event['x']) <= COLUMN * space or whole_bar_pair)
                partner = any(other is event.get('partner') or other.get('partner') is event for other in column)
                # ... or the other way round: the lower voice at the left with its stem down at its left side, the
                # upper voice at the right with its stem up at its right side, and the heads touch.
                touching = SECOND_TOUCH is not None and event['stem_x'] is not None and event['voice'] == 1 \
                    and all(other['voice'] == 2 for other in column) \
                    and any(other['stem_x'] is not None and (
                        # A half note and a quarter note in unison can have stems on the outside.
                        (event['place'] == other['place']
                         and {event['length'], other['length']} == {1, 2}
                         and 0.8 * space <= event['x'] - other['x'] <= 1.3 * space
                         and event['head']['x0'] - other['head']['x1'] <= 0.1 * space)
                        or (event['place'] - other['place'] == 1
                         and event['head']['x0'] - other['head']['x1'] <= SECOND_TOUCH[0] * space
                         and event['x'] - other['x'] >= SECOND_TOUCH[1] * space)
                        or (not event['head'].get('crisp_page') and not other['head'].get('crisp_page')
                            and event['length'] == other['length'] and event['length'] >= Fraction(1)
                            and (
                                (event['place'] - other['place'] == 2
                                 and event['head']['x0'] - other['head']['x1'] <= 0.12 * space
                                 and 0.95 * space <= event['x'] - other['x'] <= 1.45 * space)
                                or (event['place'] - other['place'] == 1
                                    and event['head']['x0'] - other['head']['x1'] <= 0.42 * space
                                    and 0.95 * space <= event['x'] - other['x'] <= 1.38 * space
                                    and not any(third is not event and third is not other
                                                and abs(third['x'] - event['x']) <= 0.85 * space
                                                for third in measure))
                            ))
                    ) for other in column)
                # A third voice: two notes with their stems to one side, each on its own stem, closer than a head is
                # wide. One cannot follow the other there: they begin together.
                stacked = bool(STACKED) and event['stem_x'] is not None and any(
                    other['voice'] == event['voice'] and other['stem_x'] is not None and other['place'] != event['place']
                    and (abs(other['x'] - event['x']) <= STACKED * space
                         or (abs(other['place'] - event['place']) >= 5 and other['length'] == event['length']
                             and abs(other['x'] - event['x']) <= 0.78 * space)
                         or (other['length'] == event['length'] and event['length'] >= Fraction(1)
                             and abs(other['x'] - event['x']) <= 0.80 * space
                             and event['head']['x0'] - other['head']['x1'] <= 0.10 * space)
                         or (other['head'].get('hollow') and event['head'].get('hollow')
                             and other['length'] == event['length'] and abs(other['place'] - event['place']) == 1
                             and 0 < event['x'] - other['x'] <= 0.90 * space
                             and event['head']['x0'] - other['head']['x1'] <= 0.15 * space)
                         or STACKED_NEAR is not None and abs(other['x'] - event['x']) <= STACKED_NEAR[0] * space
                         and 0 < other['place'] - event['place'] <= STACKED_NEAR[2]
                         and event['head']['x0'] - other['head']['x1'] <= STACKED_NEAR[1] * space
                         and not other['head'].get('hollow') and not event['head'].get('hollow')
                         and STACKED_NEAR[4] * space <= other['head']['x1'] - other['head']['x0'] + 1
                         <= STACKED_NEAR[3] * (event['head']['x1'] - event['head']['x0'] + 1)) for other in column)
                # Two whole notes side by side on one pitch or a second apart: two voices in unison or a second.
                twin = WHOLE_TWIN is not None and event['stem_x'] is None and event['head'].get('hollow') and any(
                    other['stem_x'] is None and other['head'].get('hollow') and abs(other['place'] - event['place']) <= 1
                    and 0 < event['x'] - other['x'] <= WHOLE_TWIN[0] * space
                    and event['head']['x0'] - other['head']['x1'] <= WHOLE_TWIN[1] * space for other in column)
                # Final whole notes in unison can have a wider gap after a chord in the same measure.
                if (not twin and WHOLE_TWIN is not None and event is events[-1] and column is columns[-1]
                        and len(column) == 1 and event['length'] == 4 and event['stem_x'] is None
                        and event['head'].get('hollow') and column[0]['head'].get('hollow')):
                    other = column[0]
                    twin = (other['stem_x'] is None and other['length'] == 4 and other['place'] == event['place']
                            and 0 < event['x'] - other['x'] <= 2.2 * space
                            and event['head']['x0'] - other['head']['x1'] <= 0.6 * space
                            and any(len(c) > 1 and not c[0].get('rest') for c in columns[:-1])
                            and len({n['voice'] for n in events if n['stem_x'] is not None}) == 2)
                # Slightly staggered upper moving 8th/16th (above middle line, so stem points down) over a lower
                # sustained hollow note on non-crisp handwritten pages.
                stagger_hi_8th = (
                    not event['head'].get('crisp_page') and not event['head'].get('hollow')
                    and event['length'] < Fraction(1) and event['voice'] == 2 and event['place'] >= 0
                    and any(
                        not other['head'].get('crisp_page') and other['head'].get('hollow')
                        and other['length'] >= Fraction(2) and event['place'] - other['place'] >= 3
                        and 0.0 < event['x'] - other['x'] <= 1.10 * space
                        for other in column
                    )
                )
                if same_attack or same_head or same_stem or other_voice or one_line or stemless or partner or touching or stacked or twin or stagger_hi_8th:
                    column.append(event)
                    break
            else:
                columns.append([event])
        out.append(columns)
    # Convert undotted stemless half-note candidates only in multi-column bars, never solo whole-bar whole notes.
    for columns in out:
        if len(columns) >= 2:
            for column in columns:
                for ev in column:
                    if not ev.get('rest') and ev['head'].get('half_stemless_multi') and ev['length'] == Fraction(4):
                        ev['head']['half_stemless'] = True
                        ev['length'] = Fraction(2)
                        ev['agreed'] = True
    # On a two-voice staff, split opposite-kind heads that accidentally grabbed the other voice's stem,
    # and route stemless filled columns to the free voice when the opposite voice is holding a note.
    for columns in out:
        for column in columns:
            # Unify a hollow head on the same stem as a filled chord partner when SymNet confirms filled.
            for ev in column:
                if ev.get('rest') or not ev['head'].get('hollow') or ev['stem_x'] is None:
                    continue
                sym = ev['head'].get('symnet')
                if sym is None or float(sym[0]) < 0.95 or float(sym[1]) > 0.02:
                    continue
                partner = next((other for other in column
                                if other is not ev and not other.get('rest') and other['voice'] == ev['voice']
                                and not other['head'].get('hollow') and other['stem_x'] is not None
                                and abs(other['stem_x'] - ev['stem_x']) <= 0.35 * space
                                and ev['length'] == 2 * other['length']), None)
                if partner is not None:
                    ev['head']['hollow'] = False
                    ev['length'] = partner['length']
                    ev['agreed'] = True
    staff_voices = {ev['voice'] for cols in out for col in cols for ev in col if not ev.get('rest') and ev['stem_x'] is not None}
    if len(staff_voices) == 2:
        # Route a high filled 8th/16th (above middle line -> down-stem) merged over a lower sustained hollow
        # note into voice 1 BEFORE double-stem duplicate pruning so the lower hollow note keeps only voice 2.
        for columns in out:
            for column in columns:
                notes_sh = [ev for ev in column if not ev.get('rest')]
                if len(notes_sh) < 2:
                    continue
                for ev in notes_sh:
                    if not ev['head'].get('crisp_page') and not ev['head'].get('hollow') \
                            and ev['length'] < Fraction(1) and ev['voice'] == 2 and ev['place'] >= 0 \
                            and any(o is not ev and o['head'].get('hollow') and o['length'] >= Fraction(2)
                                    and ev['place'] - o['place'] >= 3 for o in notes_sh):
                        ev['voice'] = 1
        # Remove spurious duplicate voice events on double-stemmed heads when another note already occupies that voice on the outer side.
        for columns in out:
            for column in columns:
                by_head: dict[int, list[dict]] = {}
                for ev in column:
                    if not ev.get('rest'):
                        by_head.setdefault(id(ev['head']), []).append(ev)
                drop_ids: set[int] = set()
                for hid, evs in by_head.items():
                    if len(evs) != 2:
                        continue
                    v1_ev = next((ev for ev in evs if ev['voice'] == 1), None)
                    v2_ev = next((ev for ev in evs if ev['voice'] == 2), None)
                    if v1_ev is None or v2_ev is None:
                        continue
                    has_lower_v2 = any(not o.get('rest') and id(o['head']) != hid and o['voice'] == 2
                                       and o['place'] < v2_ev['place'] for o in column)
                    has_upper_v1 = any(not o.get('rest') and id(o['head']) != hid and o['voice'] == 1
                                       and o['place'] > v1_ev['place'] for o in column)
                    if not has_upper_v1 and not has_lower_v2:
                        hi_v2 = [o for o in column if not o.get('rest') and id(o['head']) != hid
                                 and o['voice'] == 2 and o['place'] >= v1_ev['place'] + 2
                                 and (not v1_ev['head'].get('crisp_page') or abs(o['x'] - v1_ev['x']) <= 0.35 * space)]
                        if hi_v2:
                            for o in hi_v2:
                                o['voice'] = 1
                            has_upper_v1 = True
                    if has_lower_v2 and not has_upper_v1:
                        drop_ids.add(id(v2_ev))
                    elif has_upper_v1 and not has_lower_v2:
                        drop_ids.add(id(v1_ev))
                if drop_ids:
                    column[:] = [ev for ev in column if id(ev) not in drop_ids]

        prev_tie_voices: dict[int, set[int]] = {}
        sim_v2_events = [
            ev
            for cols in out for col in cols
            if any(not o.get('rest') and o['voice'] == 1 for o in col)
            for ev in col if not ev.get('rest') and ev['voice'] == 2
        ]
        sim_v2_places = [ev['place'] for ev in sim_v2_events]
        mean_sim_v2 = (sum(sim_v2_places) / len(sim_v2_places)) if sim_v2_places else None
        is_ison_staff = False
        if len(sim_v2_events) >= 2 and mean_sim_v2 is not None and mean_sim_v2 <= -1.0:
            hollow_v2 = sum(1 for ev in sim_v2_events if ev['head'].get('hollow') and ev['length'] >= Fraction(2))
            pl_counts: dict[int, int] = {}
            for _pl in sim_v2_places:
                pl_counts[_pl] = pl_counts.get(_pl, 0) + 1
            min_hol_r = 0.70 if mean_sim_v2 <= -2.0 else 0.80
            min_plc_r = 0.65 if mean_sim_v2 <= -2.0 else 0.70
            if hollow_v2 >= min_hol_r * len(sim_v2_events) and max(pl_counts.values()) >= min_plc_r * len(sim_v2_events):
                is_ison_staff = True
        staff_col_dxs = sorted(
            cols[i + 1][0]['x'] - cols[i][0]['x']
            for cols in out for i in range(len(cols) - 1)
            if cols[i + 1][0]['x'] > cols[i][0]['x']
        )
        staff_med_dx = staff_col_dxs[len(staff_col_dxs) // 2] if staff_col_dxs else 0.0
        wide_hand_spacing = (
            len(staff_col_dxs) >= 4
            and staff_med_dx >= 2.5 * space
        )
        for bar_index, columns in enumerate(out):
            bar_beats = targets[bar_index]
            for column in columns:
                notes_col = [ev for ev in column if not ev.get('rest')]
                voices_col = {ev['voice'] for ev in notes_col}
                if len(voices_col) == 1 and len(notes_col) >= 2:
                    v = next(iter(voices_col))
                    hollows = [ev for ev in notes_col if ev['head'].get('hollow') and ev['length'] >= 2]
                    filleds = [ev for ev in notes_col if not ev['head'].get('hollow') and ev['length'] < 2]
                    if hollows and filleds:
                        h_ok = all(ev['head'].get('symnet') is None or float(ev['head']['symnet'][1]) + float(ev['head']['symnet'][2]) >= 0.85
                                   for ev in hollows)
                        f_ok = all(ev['head'].get('symnet') is None or float(ev['head']['symnet'][0]) >= 0.90
                                   for ev in filleds)
                        if h_ok and f_ok:
                            if (v == 1 and max(ev['place'] for ev in filleds) < min(ev['place'] for ev in hollows)) or \
                               (v == 2 and min(ev['place'] for ev in filleds) > max(ev['place'] for ev in hollows)):
                                for ev in filleds:
                                    ev['voice'] = 3 - v
                                    ev['stem_x'] = None
                            elif (v == 2 and min(ev['place'] for ev in hollows) > max(ev['place'] for ev in filleds)) or \
                                 (v == 1 and max(ev['place'] for ev in hollows) < min(ev['place'] for ev in filleds)):
                                # A hollow note on the outer side of a filled chord grabbed the opposite voice stem.
                                for ev in hollows:
                                    ev['voice'] = 3 - v
                                    ev['stem_x'] = None
                                    sym = ev['head'].get('symnet')
                                    if sym is not None and ev['length'] == Fraction(2) and (
                                            float(sym[2]) >= 0.85 or (float(sym[2]) > float(sym[1]) and len(ev['head'].get('stems', [])) == 1)):
                                        ev['length'] = Fraction(4)
                                        ev['agreed'] = True

                # Fix M3: Same-column vertically stacked heads (abs(dx) <= 0.35*space) cannot have inverted
                # voices (voice 1 strictly below voice 2 with the same hollow kind and same duration).
                if len(voices_col) == 2 and len(notes_col) >= 2:
                    v1_evs = [ev for ev in notes_col if ev['voice'] == 1]
                    v2_evs = [ev for ev in notes_col if ev['voice'] == 2]
                    if v1_evs and v2_evs:
                        # Case A: upper voice=2 head grabbed a lower voice=2 stem passing beneath a same-kind voice=1 head.
                        for hi in list(v2_evs):
                            low_v1 = [lo for lo in v1_evs
                                      if hi['place'] > lo['place'] and hi['length'] == lo['length']
                                      and bool(hi['head'].get('hollow')) == bool(lo['head'].get('hollow'))
                                      and abs(hi['x'] - lo['x']) <= 0.35 * space]
                            if low_v1 and any(o['place'] < low_v1[0]['place'] for o in v2_evs if o is not hi):
                                hi['voice'] = 1
                                hi['stem_x'] = low_v1[0]['stem_x']
                        # Case B: pure 2-note vertically stacked chord with inverted up/down stem attachment.
                        v1_evs = [ev for ev in notes_col if ev['voice'] == 1]
                        v2_evs = [ev for ev in notes_col if ev['voice'] == 2]
                        if len(notes_col) == 2 and len(v1_evs) == 1 and len(v2_evs) == 1:
                            lo, hi = v1_evs[0], v2_evs[0]
                            lo_st = lo['head'].get('stems') or []
                            hi_st = hi['head'].get('stems') or []
                            true_crossing = (
                                len(lo_st) == 1 and lo_st[0].get('direction') == 'up' and lo_st[0]['x'] > lo['x']
                                and len(hi_st) == 1 and hi_st[0].get('direction') == 'down' and hi_st[0]['x'] < hi['x']
                                and ((hi['head'].get('crisp_page') and abs(hi['x'] - lo['x']) > 0.35 * space)
                                     or (lo['x'] - hi['x']) >= 0.65 * space)
                            )
                            dx_ok = abs(hi['x'] - lo['x']) <= (
                                0.65 if hi['place'] - lo['place'] >= 2
                                else (0.55 if not hi['head'].get('crisp_page') and not lo['head'].get('crisp_page') else 0.35)
                            ) * space
                            same_kind_len = (hi['length'] == lo['length']
                                             and bool(hi['head'].get('hollow')) == bool(lo['head'].get('hollow')))
                            mixed_hand = (not hi['head'].get('crisp_page') and not lo['head'].get('crisp_page')
                                          and hi['place'] - lo['place'] >= 2)
                            if not true_crossing and hi['place'] > lo['place'] and (same_kind_len or mixed_hand) and dx_ok:
                                hi['voice'], lo['voice'] = 1, 2
                                hi['stem_x'], lo['stem_x'] = lo['stem_x'], hi['stem_x']
                        # Case C: upper filled note grabbed lower hollow chord's down-stem while the upper hollow note
                        # grabbed the filled note's up-stem in a 3+ note same-column polyphonic chord.
                        elif len(notes_col) >= 3 and len(v1_evs) == 1 and v1_evs[0]['head'].get('hollow'):
                            mid = v1_evs[0]
                            top_f = [e for e in v2_evs if not e['head'].get('hollow') and e['place'] > mid['place']
                                     and abs(e['x'] - mid['x']) <= 0.35 * space]
                            bot_h = [e for e in v2_evs if e['head'].get('hollow') and e['place'] < mid['place']
                                     and e['length'] == mid['length'] and abs(e['x'] - mid['x']) <= 0.35 * space]
                            if top_f and bot_h:
                                up_sx = mid['stem_x']
                                dn_sx = bot_h[0]['stem_x']
                                for e in top_f:
                                    e['voice'] = 1
                                    e['stem_x'] = up_sx
                                mid['voice'] = 2
                                mid['stem_x'] = dn_sx
                        # Case D: a voice=1 note sits strictly below all voice=2 notes in the same column
                        # while another voice=1 note sits strictly above voice=2 (e.g. Bass chord lower octave
                        # that grabbed the Tenor up-stem or lost its stem). Route it to voice=2 when lengths match.
                        v1_evs = [ev for ev in notes_col if ev['voice'] == 1]
                        v2_evs = [ev for ev in notes_col if ev['voice'] == 2]
                        if len(v1_evs) >= 2 and v2_evs:
                            min_v2_p = min(ev['place'] for ev in v2_evs)
                            max_v2_p = max(ev['place'] for ev in v2_evs)
                            v2_lens_d = {ev['length'] for ev in v2_evs}
                            if any(ev['place'] > max_v2_p for ev in v1_evs):
                                for ev in v1_evs:
                                    if ev['place'] <= min_v2_p - 2 and ev['length'] in v2_lens_d \
                                            and any(abs(ev['x'] - v2e['x']) <= 0.65 * space for v2e in v2_evs):
                                        ev['voice'] = 2
                                        ev['stem_x'] = v2_evs[0]['stem_x']

                # Split pure stemless whole-note chords (>= 2 notes), including side-by-side unison WHOLE_TWIN pairs
                # and 3-4 note stemless whole-note chords (Fix M4: route untied lower notes under tied voice=1 notes,
                # or bottom half of 3+ whole-note chords, into voice=2).
                if len(notes_col) >= 2 and all(ev['stem_x'] is None and ev['length'] >= 4 for ev in notes_col) \
                        and len({ev['voice'] for ev in notes_col}) == 1:
                    if len(notes_col) == 2:
                        first, second = notes_col[0], notes_col[1]
                        if first['place'] != second['place']:
                            high_ev, low_ev = (first, second) if first['place'] > second['place'] else (second, first)
                            high_ev['voice'], low_ev['voice'] = 1, 2
                        else:
                            tied_ev = next((ev for ev in notes_col if ev['head'].get('tie_stop')), None)
                            untied_ev = next((ev for ev in notes_col if ev is not tied_ev), None)
                            if tied_ev is not None and untied_ev is not None and len(prev_tie_voices.get(tied_ev['place'], set())) == 1:
                                pv = next(iter(prev_tie_voices[tied_ev['place']]))
                                tied_ev['voice'] = pv
                                untied_ev['voice'] = 3 - pv
                            else:
                                first['voice'], second['voice'] = 1, 2
                    else:
                        def _w_rank(ev: dict) -> tuple[int, int]:
                            pv_set = prev_tie_voices.get(ev['place'], set())
                            if ev['head'].get('tie_stop') and len(pv_set) == 1:
                                t_pref = 1 if 1 in pv_set else -1
                            elif ev['head'].get('tie_start'):
                                t_pref = 1
                            else:
                                t_pref = 0
                            return (-int(round(ev['place'])), -t_pref)
                        ordered_w = sorted(notes_col, key=_w_rank)
                        tied_v1 = [ev for ev in ordered_w if ev['head'].get('tie_stop') and 1 in prev_tie_voices.get(ev['place'], set())]
                        untied_w = [ev for ev in ordered_w if ev not in tied_v1]
                        if tied_v1 and untied_w and max(ev['place'] for ev in untied_w) < min(ev['place'] for ev in tied_v1):
                            for ev in tied_v1:
                                ev['voice'] = 1
                            for ev in untied_w:
                                ev['voice'] = 2
                        else:
                            cut = (len(ordered_w) + 1) // 2
                            if (bar_index and len(columns) == 1 and out[bar_index - 1]
                                    and _lower_chord_continues(out[bar_index - 1][-1], ordered_w)):
                                cut = 1
                            for ev in ordered_w[:cut]:
                                ev['voice'] = 1
                            for ev in ordered_w[cut:]:
                                ev['voice'] = 2

                # Fix M4B: In a 2-voice column where voice 1 continues a held tie (tie_stop from voice 1) and
                # another untied voice-1 note sits strictly below it with the same duration as a voice-2 note
                # below (e.g. a Bass octave under a held Tenor tie), route that lower untied note to voice 2.
                v1_m4 = [ev for ev in notes_col if ev['voice'] == 1]
                v2_m4 = [ev for ev in notes_col if ev['voice'] == 2]
                if len(v1_m4) >= 2 and v2_m4:
                    tied_v1 = [ev for ev in v1_m4 if ev['head'].get('tie_stop') and 1 in prev_tie_voices.get(ev['place'], set())]
                    if tied_v1:
                        min_tied_pl = min(ev['place'] for ev in tied_v1)
                        v2_lens = {ev['length'] for ev in v2_m4}
                        min_v2_pl = min(ev['place'] for ev in v2_m4)
                        max_v2_pl = max(ev['place'] for ev in v2_m4)
                        for ev in v1_m4:
                            if ev not in tied_v1 and not ev['head'].get('tie_stop') and ev['place'] < min_tied_pl \
                                    and (ev['place'] > max_v2_pl or ev['place'] < min_v2_pl) and ev['length'] in v2_lens:
                                ev['voice'] = 2

                # Keep stemless whole notes on the correct voice side in mixed stemmed and stemless columns,
                # and route a solo tied stemless whole note to its incoming tied voice.
                if len(notes_col) == 1 and notes_col[0]['stem_x'] is None and notes_col[0]['length'] >= 4 \
                        and notes_col[0]['head'].get('tie_stop'):
                    _pv_solo = prev_tie_voices.get(notes_col[0]['place'], set())
                    if len(_pv_solo) == 1:
                        notes_col[0]['voice'] = next(iter(_pv_solo))
                stemmed_col = [ev for ev in notes_col if ev['stem_x'] is not None]
                stemless_wholes = [ev for ev in notes_col if ev['stem_x'] is None and ev['length'] >= 4]
                if stemmed_col and stemless_wholes:
                    v1_st = [ev['place'] for ev in stemmed_col if ev['voice'] == 1]
                    v2_st = [ev['place'] for ev in stemmed_col if ev['voice'] == 2]
                    for ev in stemless_wholes:
                        if v1_st and not v2_st and ev['place'] < min(v1_st):
                            ev['voice'] = 2
                        elif v2_st and not v1_st and ev['place'] > max(v2_st):
                            ev['voice'] = 1

                col_started: set[tuple[int, int]] = set()
                for ev in notes_col:
                    if ev['head'].get('tie_start'):
                        prev_tie_voices.setdefault(ev['place'], set()).add(ev['voice'])
                        col_started.add((ev['place'], ev['voice']))
                for ev in notes_col:
                    if not ev['head'].get('tie_start') and (ev['place'], ev['voice']) not in col_started:
                        s = prev_tie_voices.get(ev['place'])
                        if s is not None:
                            s.discard(ev['voice'])
                            if not s:
                                prev_tie_voices.pop(ev['place'], None)

            # When a bar opens with stemless whole note(s) and later columns hold only one voice on one pitch side,
            # keep all opening whole notes in the holding opposite voice (and merge a single slightly-offset pedal
            # whole note into columns[1] when it would otherwise overflow the bar).
            if len(columns) >= 2:
                first_notes = [ev for ev in columns[0] if not ev.get('rest')]
                later_notes = [ev for col in columns[1:] for ev in col if not ev.get('rest')]
                if len(first_notes) >= 1 and all(ev['stem_x'] is None and ev['length'] >= 4 for ev in first_notes) \
                        and later_notes and all(ev['stem_x'] is not None for ev in later_notes):
                    later_vs = {ev['voice'] for ev in later_notes}
                    single_melody_drone = (
                        len(later_vs) == 2 and len(first_notes) == 1
                        and not first_notes[0]['head'].get('crisp_page')
                        and all(len([e for e in col if not e.get('rest')]) == 1 for col in columns[1:])
                    )
                    if len(later_vs) == 1 or single_melody_drone:
                        if len(later_vs) == 1:
                            lv = next(iter(later_vs))
                        elif min(ev['place'] for ev in later_notes) > first_notes[0]['place']:
                            lv = 1
                        elif max(ev['place'] for ev in later_notes) < first_notes[0]['place']:
                            lv = 2
                        else:
                            lv = 0
                        if (lv == 1 and min(ev['place'] for ev in later_notes) > max(ev['place'] for ev in first_notes)) or \
                           (lv == 2 and max(ev['place'] for ev in later_notes) < min(ev['place'] for ev in first_notes)):
                            if len(first_notes) >= 2:
                                for ev in first_notes:
                                    ev['voice'] = 3 - lv
                            else:
                                dx_p = float(columns[1][0]['x']) - float(first_notes[0]['x'])
                                later_sum = sum(
                                    (min(ev['length'] for ev in col if not ev.get('rest'))
                                     for col in columns[1:] if any(not ev.get('rest') for ev in col)),
                                    Fraction(0),
                                )
                                pedal_len = first_notes[0]['length']
                                over_bar = (bar_beats is not None and pedal_len + later_sum > bar_beats
                                            and later_sum >= bar_beats - Fraction(1))
                                tight_eq = (dx_p <= 2.4 * space and later_sum == pedal_len)
                                if dx_p <= 3.6 * space and (over_bar or tight_eq):
                                    if single_melody_drone:
                                        for ev in later_notes:
                                            ev['voice'] = lv
                                    first_notes[0]['voice'] = 3 - lv
                                    columns[1].append(first_notes[0])
                                    columns.pop(0)

            # While a stemless whole note is still sustaining in one voice, an opposite-register filled chord
            # member sharing a column with a moving-voice note of the same length (e.g. a mis-stemmed inner
            # tenor chord note above a sustained bass whole note) belongs to the moving voice, not the held voice.
            if len(columns) >= 2:
                hold_until: dict[int, tuple[Fraction, Fraction, float, float]] = {}
                cur_t = {1: Fraction(0), 2: Fraction(0)}
                for col in columns:
                    notes_c = [ev for ev in col if not ev.get('rest')]
                    for v_hold in (1, 2):
                        if v_hold not in hold_until:
                            continue
                        v_move = 3 - v_hold
                        end_h, span, lo_h, hi_h = hold_until[v_hold]
                        if cur_t[v_move] < end_h:
                            # A half note and a whole note can fill the span of a dotted whole note.
                            if len(col) == len(notes_c) == 1 and span == 6 and end_h - cur_t[v_move] == 4:
                                note = notes_c[0]
                                if (note['voice'] == v_hold and note['stem_x'] is None and note['length'] == 4
                                        and note['head'].get('hollow')
                                        and ((v_hold == 1 and note['place'] < lo_h)
                                             or (v_hold == 2 and note['place'] > hi_h))):
                                    note['voice'] = v_move
                            move_evs = [ev for ev in notes_c if ev['voice'] == v_move and not ev['head'].get('hollow')]
                            bad_evs = [
                                ev for ev in notes_c
                                if ev['voice'] == v_hold and not ev['head'].get('hollow')
                                # Opposite stems on one head start a unison. Keep one note in each voice.
                                and not any(m['head'] is ev['head'] for m in move_evs)
                                and ev['stem_x'] is not None
                                and ((v_hold == 2 and float(ev['place']) >= hi_h + 3.0)
                                     or (v_hold == 1 and float(ev['place']) <= lo_h - 3.0))
                                and any(m['length'] == ev['length'] and abs(float(m['x']) - float(ev['x'])) <= 0.45 * space for m in move_evs)
                            ]
                            for ev in bad_evs:
                                ev['voice'] = v_move
                    vs_c = {ev['voice'] for ev in col}
                    on_c = max((cur_t[v] for v in vs_c), default=Fraction(0))
                    for v in vs_c:
                        v_evs = [ev for ev in col if ev['voice'] == v]
                        v_len = min(ev['length'] for ev in v_evs)
                        cur_t[v] = on_c + v_len
                        whs = [ev for ev in v_evs if not ev.get('rest') and ev['stem_x'] is None and ev['length'] >= Fraction(4)]
                        if whs:
                            hold_until[v] = (on_c + v_len, v_len, min(e['place'] for e in whs),
                                             max(e['place'] for e in whs))
                        elif v in hold_until and on_c >= hold_until[v][0]:
                            del hold_until[v]

            # Merge side-by-side unison hollow pairs (whole + half, or down-stem half + up-stem half)
            # that sat wider than COLUMN/ONE_LINE and split across two adjacent columns.
            if len(columns) >= 3:
                target_b = bar_beats if bar_beats is not None else Fraction(4)
                merged_cols: list[list[dict]] = []
                ci = 0
                while ci < len(columns):
                    if ci + 1 < len(columns) and len(columns[ci]) == 1 and len(columns[ci + 1]) == 1:
                        e0, e1 = columns[ci][0], columns[ci + 1][0]
                        if (not e0.get('rest') and not e1.get('rest')
                                and e0['head'].get('hollow') and e1['head'].get('hollow')
                                and abs(e0['place'] - e1['place']) <= 1):
                            dx_u = float(e1['x']) - float(e0['x'])
                            # Case 1: opposite-voice unison (v2 down-stem left, v1 up-stem right)
                            if (e0['voice'] == 2 and e1['voice'] == 1
                                    and e0['place'] == e1['place']
                                    and 0.0 < dx_u <= 2.6 * space):
                                merged_cols.append([e0, e1])
                                ci += 2
                                continue
                            # Case 2: same-voice unison whole + shorter hollow pair that overflows bar_beats
                            if (e0['voice'] == e1['voice'] == 1
                                    and not any(not ev.get('rest') and ev['voice'] == 2 for col in columns for ev in col)
                                    and 0.0 < dx_u <= 3.3 * space
                                    and max(e0['length'], e1['length']) >= Fraction(4)
                                    and min(e0['length'], e1['length']) < Fraction(4)):
                                s_tot = sum((min(ev['length'] for ev in col) for col in columns), Fraction(0))
                                long_ev, short_ev = (e0, e1) if e0['length'] >= e1['length'] else (e1, e0)
                                new_s1 = s_tot - long_ev['length']
                                if s_tot > target_b and new_s1 == long_ev['length']:
                                    short_ev['voice'] = 1
                                    long_ev['voice'] = 2
                                    merged_cols.append([short_ev, long_ev])
                                    ci += 2
                                    continue
                    merged_cols.append(columns[ci])
                    ci += 1
                if len(merged_cols) != len(columns):
                    columns[:] = merged_cols

            # In an overflowing metered bar, merge tightly staggered opposite-voice same-duration chord pairs
            # (handwritten horizontal slant wider than COLUMN) when merging restores bar_beats cleanly.
            if bar_beats is not None and len(columns) >= 2:
                def _sim_end(cols_s: list[list[dict]]) -> Fraction:
                    fr = {1: Fraction(0), 2: Fraction(0)}
                    lo, ls = None, None
                    for c_s in cols_s:
                        vs = {e['voice'] for e in c_s}
                        on = max(fr[v] for v in vs)
                        if lo is not None and on <= lo:
                            on = lo + ls
                        for v in vs:
                            fr[v] = on + min(e['length'] for e in c_s if e['voice'] == v)
                        lo = on
                        ls = min(e['length'] for e in c_s)
                    return max(fr.values())

                cur_end = _sim_end(columns)
                while cur_end > bar_beats and len(columns) >= 2:
                    best_m = None
                    for ci_m in range(len(columns) - 1):
                        if len(columns[ci_m]) != 1 or len(columns[ci_m + 1]) != 1:
                            continue
                        e0, e1 = columns[ci_m][0], columns[ci_m + 1][0]
                        if e0.get('rest') or e1.get('rest'):
                            continue
                        if {e0['voice'], e1['voice']} != {1, 2}:
                            continue
                        same_len = (e0['length'] == e1['length'])
                        if not same_len and (e0['head'].get('crisp_page') or e1['head'].get('crisp_page')):
                            continue
                        v1_e = e0 if e0['voice'] == 1 else e1
                        v2_e = e1 if e0['voice'] == 1 else e0
                        if v1_e['place'] < v2_e['place']:
                            continue
                        dx_m = float(e1['x']) - float(e0['x'])
                        wide_stagger = False
                        max_dx = 1.35 if same_len else 1.25
                        if same_len and dx_m > max_dx * space and len(columns) >= 3:
                            s1 = sum((min(e['length'] for e in c if e['voice'] == 1) for c in columns if any(e['voice'] == 1 for e in c)), Fraction(0))
                            s2 = sum((min(e['length'] for e in c if e['voice'] == 2) for c in columns if any(e['voice'] == 2 for e in c)), Fraction(0))
                            if s1 == s2 == bar_beats and any(len({e['voice'] for e in c}) == 2 for c in columns):
                                max_dx = 4.8
                                wide_stagger = True
                        if not (0.0 <= dx_m <= max_dx * space):
                            continue
                        trial = columns[:ci_m] + [[e0, e1]] + columns[ci_m + 2:]
                        tr_end = _sim_end(trial)
                        ok_end = (tr_end == bar_beats) if wide_stagger else (
                            (tr_end < cur_end and tr_end >= bar_beats) if same_len else (
                                tr_end == bar_beats or (tr_end < cur_end and tr_end >= bar_beats and dx_m <= 1.05 * space)
                            )
                        )
                        if ok_end:
                            if best_m is None or dx_m < best_m[0]:
                                best_m = (dx_m, ci_m, tr_end)
                    if best_m is None:
                        break
                    _, ci_m, cur_end = best_m
                    columns[ci_m:ci_m + 2] = [[columns[ci_m][0], columns[ci_m + 1][0]]]

            # On non-crisp handwritten bars with wide note spacing (including unmetered chant/hymns),
            # merge slanted chord pairs and stemless whole-note pedals under moving voices.
            if wide_hand_spacing and len(columns) >= 2:
                slanted_merged: list[list[dict]] = []
                ci_s = 0
                while ci_s < len(columns):
                    if ci_s + 1 < len(columns) and len(columns[ci_s]) == 1 and len(columns[ci_s + 1]) == 1:
                        e0, e1 = columns[ci_s][0], columns[ci_s + 1][0]
                        if (not e0.get('rest') and not e1.get('rest')
                                and not e0['head'].get('crisp_page') and not e1['head'].get('crisp_page')):
                            dx_s = float(e1['x']) - float(e0['x'])
                            max_opp_dx = (min(1.30 * space, 0.35 * staff_med_dx)
                                          if staff_med_dx >= 3.2 * space else 0.90 * space)
                            opp_same_len = (
                                {e0['voice'], e1['voice']} == {1, 2}
                                and e0['length'] >= Fraction(1) and e0['length'] == e1['length']
                                and 0.0 <= dx_s <= max_opp_dx
                            )
                            hollow_slanted = (
                                staff_med_dx >= 3.2 * space
                                and e0['length'] >= Fraction(2) and e0['length'] == e1['length']
                                and e0['head'].get('hollow') and e1['head'].get('hollow')
                                and abs(e0['place'] - e1['place']) >= 3
                                and 0.0 <= dx_s <= min(1.10 * space, 0.30 * staff_med_dx)
                            )
                            whole_pedal = False
                            if 0.0 <= dx_s <= 1.15 * space and abs(e0['place'] - e1['place']) >= 2:
                                for cand_w, cand_m in ((e0, e1), (e1, e0)):
                                    if (cand_w['stem_x'] is None and cand_w['length'] >= Fraction(4)
                                            and cand_m['length'] <= Fraction(2)):
                                        rem_dur = sum(
                                            (max((ev['length'] for ev in c), default=Fraction(0))
                                             for c in columns[ci_s + 2:]),
                                            Fraction(0),
                                        )
                                        if rem_dur >= Fraction(1) and rem_dur == cand_w['length'] - cand_m['length']:
                                            whole_pedal = True
                                            break
                            if opp_same_len or hollow_slanted or whole_pedal:
                                if e1['place'] > e0['place']:
                                    e1['voice'], e0['voice'] = 1, 2
                                elif e0['place'] > e1['place']:
                                    e0['voice'], e1['voice'] = 1, 2
                                slanted_merged.append([e0, e1])
                                ci_s += 2
                                continue
                    slanted_merged.append(columns[ci_s])
                    ci_s += 1
                if len(slanted_merged) != len(columns):
                    columns[:] = slanted_merged

            bar_voices = {ev['voice'] for col in columns for ev in col if not ev.get('rest')}
            has_v1_rest = any(ev.get('rest') and ev['voice'] == 1 for col in columns for ev in col)
            has_v2_rest = any(ev.get('rest') and ev['voice'] == 2 for col in columns for ev in col)
            # Standard single-voice stem-flip engraving: in a purely monophonic bar (zero simultaneous
            # 2-voice columns and zero voice-1 rests), collapse high stem-down melody notes back into voice=1.
            if not has_v1_rest and all(len({ev['voice'] for ev in col}) == 1 for col in columns):
                v1_pls = [ev['place'] for col in columns for ev in col if not ev.get('rest') and ev['voice'] == 1]
                v2_pls = [ev['place'] for col in columns for ev in col if not ev.get('rest') and ev['voice'] == 2]
                v2_lens_bar = [ev['length'] for col in columns for ev in col if not ev.get('rest') and ev['voice'] == 2]
                seq_evs = [ev for col in columns for ev in col if not ev.get('rest')]
                stepwise_flip = (
                    bool(v1_pls) and bool(v2_pls) and not has_v2_rest
                    and (bar_beats is None or _melody_duration(columns) <= bar_beats)
                    and all(
                        ev['length'] < Fraction(3)
                        and not ev['head'].get('tie_start') and not ev['head'].get('tie_stop')
                        for ev in seq_evs
                    )
                    and len(seq_evs) >= 2
                    and all(
                        a['voice'] == b['voice'] or abs(a['place'] - b['place']) <= 2
                        for a, b in zip(seq_evs, seq_evs[1:])
                    )
                )
                if v2_pls and (
                    (not v1_pls and min(v2_pls) >= 0 and (mean_sim_v2 is None or mean_sim_v2 <= -1.0))
                    or (is_ison_staff and all(ln < Fraction(4) for ln in v2_lens_bar))
                    or (v1_pls and min(v2_pls) >= 0 and max(v1_pls) <= 1 and min(v2_pls) >= max(v1_pls))
                    or (v1_pls and min(v2_pls) >= 1 and all(ln < Fraction(4) for ln in v2_lens_bar)
                        and sum(v2_pls) * len(v1_pls) > sum(v1_pls) * len(v2_pls))
                    or stepwise_flip
                    or (v1_pls and min(v2_pls) >= -1 and max(v2_pls) >= 1 and sum(v2_pls) >= 0
                        and max(v1_pls) <= 0 and sum(v2_pls) * len(v1_pls) > sum(v1_pls) * len(v2_pls) + len(v1_pls) * len(v2_pls))
                ):
                    for col in columns:
                        for ev in col:
                            ev['voice'] = 1
                    continue
            if len(bar_voices) < 2:
                continue
            free = {1: Fraction(0), 2: Fraction(0)}
            last_onset, last_shortest = None, None
            last_place: dict[int, int | None] = {1: None, 2: None}
            for column in columns:
                notes_col = [ev for ev in column if not ev.get('rest')]
                if not has_v1_rest and len(notes_col) == 1 and len(column) == 1 and notes_col[0]['voice'] == 2 \
                        and free[1] <= free[2] and (
                            (is_ison_staff and notes_col[0]['length'] < Fraction(2)
                             and (mean_sim_v2 is None or notes_col[0]['place'] > mean_sim_v2))
                            or (mean_sim_v2 is not None and mean_sim_v2 <= -1.0 and notes_col[0]['place'] >= 1
                                and notes_col[0]['length'] < Fraction(2)
                                and (last_place[1] is None or last_place[1] >= -1))
                            or (mean_sim_v2 is not None and mean_sim_v2 <= -2.0 and notes_col[0]['place'] >= -1
                                and (notes_col[0]['place'] >= 0
                                     or (last_place[1] is not None and last_place[1] >= 0)
                                     or (notes_col[0]['length'] < Fraction(2) and notes_col[0]['place'] >= mean_sim_v2 + 2)))
                        ):
                    notes_col[0]['voice'] = 1
                if notes_col and all(ev['stem_x'] is None and not ev['head'].get('hollow') for ev in notes_col):
                    if free[1] > free[2] and last_place[1] is not None and max(ev['place'] for ev in notes_col) < last_place[1]:
                        for ev in notes_col:
                            ev['voice'] = 2
                    elif free[2] > free[1] and last_place[2] is not None and min(ev['place'] for ev in notes_col) > last_place[2]:
                        for ev in notes_col:
                            ev['voice'] = 1
                col_voices = {ev['voice'] for ev in column}
                onset = max(free[v] for v in col_voices)
                if last_onset is not None and onset <= last_onset:
                    onset = last_onset + last_shortest
                for v in col_voices:
                    v_evs = [ev for ev in column if ev['voice'] == v]
                    free[v] = onset + min(ev['length'] for ev in v_evs)
                    v_notes = [ev for ev in v_evs if not ev.get('rest')]
                    if v_notes:
                        last_place[v] = max(ev['place'] for ev in v_notes) if v == 1 else min(ev['place'] for ev in v_notes)
                last_onset = onset
                last_shortest = min(ev['length'] for ev in column)
    return out


def slurred_quarters(columns: list[list[dict]], voice: int, beats: Fraction) -> bool:
    """Remove two false flags where a slur crosses both stems in a short voice."""
    # A sustained note in the other voice confirms the full duration of the bar.
    others = [ev for col in columns for ev in col if ev['voice'] != voice]
    if len(others) != 1 or others[0]['length'] != beats or others[0].get('rest'):
        return False
    part = [[ev for ev in col if ev['voice'] == voice] for col in columns]
    if any(len(group) != 1 or group[0].get('rest') for group in part):
        return False
    notes = [group[0] for group in part]
    if sum(n['length'] for n in notes) + 1 != beats:
        return False
    pair = [i for i, note in enumerate(notes) if note['length'] % 1]
    if len(pair) != 2 or pair[1] != pair[0] + 1 or any(notes[i]['length'] != Fraction(1, 2) for i in pair):
        return False
    heads = [notes[i]['head'] for i in pair]
    if not any(h.get('slur_start') or h.get('slur_stop') for h in heads):
        return False
    direction = 'up' if voice == 1 else 'down'
    for i, head in enumerate(heads):
        stems = head.get('stems') or ()
        flags = (head.get('notenet') or {}).get('flags')
        if (len(stems) != 1 or stems[0]['direction'] != direction or head.get('hollow') or head.get('dot')
                or head.get('flag_ink') or flags is None or not flags[0] > 0.5
                or head.get('tails', {}).get(direction) != 1):
            return False
        # A beam must point into the pair. The thin slur continues beyond both outer edges.
        marks = stems[0].get('marks') or ()
        if not any(m.get('right') == bool(i) and m.get('far', 0) >= 1.2 for m in marks):
            return False
        if any(m.get('thick', 1) > 0.30 or m.get('from_end', 1) > 0.65
               or (m.get('right') != bool(i) and (m.get('beam') or m.get('witness'))) for m in marks):
            return False
    for head in heads:
        head['tails'][direction] = 0
    return True


def aligned_whole(head: dict, heads: list[dict], staves: list[dict], bars: dict[int, list[float]]) -> bool:
    """Check an isolated whole note against a printed chord on the other staff."""
    kind = (head.get('notenet') or {}).get('kind')
    if kind is None or not (head.get('handdet_prob', 0) >= 0.80 and kind[2] >= 0.98):
        return False
    if (head.get('handdet_ch') != 2 or not head.get('hollow') or head.get('stems') or head.get('dot')
            or not 1.35 <= head.get('local_ink_w', 0) <= 1.95
            or abs(head['place']) > 5.25 or abs(head['place'] - round(head['place'])) > 0.25):
        return False
    index = head['staff']
    staff = staves[index]
    others = [i for i, s in enumerate(staves) if i != index and s['system'] == staff['system']]
    if len(others) != 1:
        return False
    other = others[0]
    x, space = head['cx'], staff['space']
    boundaries = bars.get(index, ())
    for left, right in zip(boundaries, boundaries[1:]):
        if not left + space < x < right - space:
            continue
        if any(h is not head and h['staff'] == index and left < h['cx'] < right for h in heads):
            return False
        # The chord must fill the same bar. A rest or a letter can resemble a single open head.
        edges = bars.get(other, ())
        if not any(abs(a - left) < space and abs(b - right) < space for a, b in zip(edges, edges[1:])):
            return False
        chord = [h for h in heads if h['staff'] == other and left < h['cx'] < right]
        return (len({round(h['place']) for h in chord}) >= 2
                and all(abs(h['cx'] - x) <= 0.30 * space and h.get('hollow') and not h.get('stems')
                        and not h.get('dot') and h.get('symnet') is not None and h['symnet'][2] >= 0.9
                        for h in chord))
    return False


def _crisp_hollow(head: dict) -> bool:
    """Return True when a head has crisp visual evidence of a printed hollow interior."""
    if not head.get('hollow') or head.get('thin'):
        return False
    nn = head.get('notenet')
    if nn is not None and float(nn['kind'][0]) >= 0.45:
        return False
    hole = float(head.get('hole', 0.0) or 0.0)
    core = head.get('core') or {}
    pale = float(core.get('pale', 0.0) or 0.0)
    pale90 = float(core.get('pale90', 0.0) or 0.0)
    if hole >= 0.10 and pale >= 0.30 and pale90 >= 0.85:
        return True
    sym = head.get('symnet')
    return hole >= 0.10 and sym is not None and float(sym[1]) >= 0.92


def _online_plain_quarter(event: dict) -> bool:
    """Return True for an undotted, unflagged filled quarter sitting directly on a staff line."""
    if event.get('rest') or event['length'] != Fraction(1):
        return False
    head = event['head']
    if head.get('hollow') or head.get('dot') or any((head.get('tails') or {}).values()):
        return False
    place = round(event['place'])
    return -4 <= place <= 4 and place % 2 == 0


def agree_lengths(plans: dict[int, list[list[list[dict]]]], bars: dict[int, list[float]], space: float,
                  rests: list[dict] | None = None, full: Fraction | None = None, steady: Fraction | None = None) -> int:
    """A music check for the staves of one system: notes that begin together and whose next notes begin together are
    as long as each other. Returns the number of lengths that were changed.

    `plans` holds what staff_columns() gave for each staff of the system, and `bars` the bar lines of each staff. The
    columns of the staves are lined up by their place along the system. From one column to the next, every voice
    that has a note in both columns says how long that step is. Where two or more voices agree and outnumber the
    others, the step is sure, and a note that says something else is changed: a flag or a dot was missed, a slur
    was taken for a beam, or the hole of a half note was filled by the copy. A note that reaches over several
    columns is only made shorter, never longer: a note can be missing after it, or a rest can stand there.

    `rests` holds the rests of the page (scorereader.rests.quarter_rests): a note with a rest after it is silent for
    a part of the way to the next note of its voice (see REST_SPAN). `full` is the sum that most bars of the page
    have (full_sum): a bar with one open step is as long (see BAR_FULL). `steady` is that sum on a page whose bars
    keep their length, or None (see BAR_OVER)."""
    changed = 0
    for votes, resting, spans, sure in _bar_steps(plans, bars, space, rests, full, steady):
        for number, following, events, length, pause in spans:
            for event in events:      # for the record: how the voices voted on this note's steps
                event['votes'] = [{str(value): votes[step][value] for value in votes[step]} for step in range(number, following)]
            if any(sure[step] is None for step in range(number, following)):
                continue
            total = sum(sure[number:following], Fraction(0))
            if total == length and CHORD_ONE:
                short = [(event['stem_x'], bool(event['head'].get('hollow'))) for event in events
                         if event['length'] == total and event['stem_x'] is not None]
                for event in events:
                    # A head of the chord that was read as longer than the others: a dot that is none, or a flag
                    # that was missed. A hollow head beside a filled one is left: by hand the hollow one is right
                    # as often.
                    if total < event['length'] <= CHORD_ONE * total and event['stem_x'] is not None \
                            and not (CHORD_DOT and event['head'].get('dot_sure') and event['length'] == total * Fraction(3, 2)) \
                            and any(abs(event['stem_x'] - x) <= 0.35 * space and hollow == bool(event['head'].get('hollow'))
                                    for x, hollow in short):
                        event['length'] = total
                        event['agreed'] = True
                        changed += 1
            if total == length or not (total in TYPES or total / Fraction(3, 2) in TYPES or total / TRIPLET in TYPES):
                continue
            leaning = any(_leans(votes, resting, sure, step) for step in range(number, following))
            if length > total:
                change = (pause or not leaning) and (SPAN_CUT or following == number + 1)
                if BAR_KEEP and full is not None \
                        and (following == len(sure) or all(event['stem_x'] is None for event in events)) \
                        and all(value is not None for value in sure[:number]) \
                        and sum(sure[:number], Fraction(0)) + length == full:
                    # The note fills the bar, and it is the last of its voice there. A note without a stem shows no
                    # voice: a later note of the staff need not be of its voice.
                    change = False
            else:
                change = following == number + 1 and (leaning or not pause)
                if not pause and total == length * Fraction(3, 2) and all(event['head'].get('dot_near') for event in events):
                    # The steps under the note say that it has a dot, and a mark that is nearly a dot stands
                    # beside it (symbols.DOT_ASK).
                    change = True
                if not change and not pause and following > number + 1 and length == Fraction(1) and total == Fraction(2) \
                        and all(_online_plain_quarter(event) for event in events):
                    # An on-line half note whose slit ink-filled, paired on the exact same multi-column span
                    # with a same-staff voice carrying a crisp hollow half note of matching length.
                    staff_idx = events[0]['head']['staff']
                    if any(
                        o_num == number and o_fol == following and o_len == total and not o_pause
                        and o_evs is not events and o_evs and not o_evs[0].get('rest')
                        and o_evs[0]['head']['staff'] == staff_idx
                        and all(not oe.get('rest') and _crisp_hollow(oe['head']) for oe in o_evs)
                        for o_num, o_fol, o_evs, o_len, o_pause in spans
                    ):
                        change = True
                if not change and not pause and following > number + 1 and length == Fraction(2) and total == Fraction(3) \
                        and all(not ev.get('rest') and ev['head'].get('hollow') and ev['stem_x'] is not None for ev in events):
                    # An undotted hollow half note (e.g. dot merged onto a ledger line) paired on the exact same
                    # multi-column span with a same-staff partner voice carrying a dotted half note of length 3.
                    staff_idx = events[0]['head']['staff']
                    if any(
                        o_num == number and o_fol == following and o_len == Fraction(3) and not o_pause
                        and o_evs is not events and o_evs and not o_evs[0].get('rest')
                        and o_evs[0]['head']['staff'] == staff_idx
                        and all(not oe.get('rest') and oe['head'].get('dot') for oe in o_evs)
                        for o_num, o_fol, o_evs, o_len, o_pause in spans
                    ):
                        change = True
            if change:
                # A ledger line can make the model change a thin slash to a dotted half.
                # Require a full bar and a new attack in all four voices on the next beat.
                if (length == 3 and total == 1 and len(events) == 1 and not pause
                        and following == number + 1 and following < len(votes)
                        and votes[number] == {1: 3, 3: 1} and votes[following] == {1: 4}
                        and steady is not None and None not in sure and sum(sure) == steady):
                    head = events[0]['head']
                    if (head.get('thin') and head.get('ledgers') and head.get('net_flip')
                            and head.get('hollow') and head.get('hole') == 0 and head.get('dot')
                            and not head.get('dot_sure') and not head.get('dot_near')
                            and len(head.get('stems', ())) == 1 and not head.get('crisp_page')):
                        head.update(hollow=False, dot=False)
                        events[0].update(length=total, agreed=True)
                        changed += 1
                        continue
                # For other handwritten notes, keep high confidence readings of the notehead, flags and dot.
                nn_veto = False
                for event in events:
                    if event.get('rest'):
                        continue
                    hd_nn = event.get('head') or {}
                    nn_ev = None if hd_nn.get('crisp_page') else hd_nn.get('notenet')
                    if nn_ev is None:
                        continue
                    cur_l = event['length']
                    # Filled (< 2) <-> Hollow (2, 3) protection
                    if (cur_l < 2 and total in (Fraction(2), Fraction(3))
                            and float(nn_ev['kind'][0]) >= 0.97 and float(nn_ev['kind'][1]) <= 0.02):
                        nn_veto = True
                        break
                    if (cur_l in (Fraction(2), Fraction(3)) and total < 2
                            and float(nn_ev['kind'][1]) >= 0.97 and float(nn_ev['kind'][0]) <= 0.02):
                        nn_veto = True
                        break
                    # Quarter (1) <-> Eighth (1/2) flag/beam protection
                    if (cur_l == Fraction(1, 2) and total == Fraction(1)
                            and float(nn_ev['flags'][1]) >= 0.97 and float(nn_ev['flags'][0]) <= 0.02):
                        nn_veto = True
                        break
                    _exact_full_bar = (
                        bool(hd_nn.get('printed_photocopy'))
                        and full is not None and sure and all(v is not None for v in sure)
                        and sum(sure, Fraction(0)) == full
                    )
                    if (cur_l == Fraction(1) and total == Fraction(1, 2)
                            and not _exact_full_bar
                            and float(nn_ev['flags'][0]) >= 0.97 and float(nn_ev['flags'][1]) <= 0.02):
                        nn_veto = True
                        break
                    # Dotted <-> Undotted protection
                    if (cur_l == total * Fraction(3, 2)
                            and float(nn_ev['dot'][1]) >= 0.992 and float(nn_ev['dot'][0]) <= 0.006):
                        nn_veto = True
                        break
                    if (total == cur_l * Fraction(3, 2)
                            and float(nn_ev['dot'][0]) >= 0.97 and float(nn_ev['dot'][1]) <= 0.02):
                        nn_veto = True
                        break
                if nn_veto:
                    continue
                for event in events:
                    if length == Fraction(1) and total == Fraction(2) and _online_plain_quarter(event):
                        event['head']['hollow'] = True
                        event['whole_span_half'] = True
                    event['length'] = total
                    event['agreed'] = True
                changed += 1
    return changed


def bar_sums(plans: dict[int, list[list[list[dict]]]], bars: dict[int, list[float]], space: float,
             rests: list[dict] | None = None) -> list[Fraction]:
    """The sums of the bars of one system whose steps are all sure, before any length is changed (see BAR_FULL)."""
    return [sum(sure, Fraction(0)) for votes, resting, spans, sure in _bar_steps(plans, bars, space, rests)
            if sure and all(value is not None for value in sure)]


def full_sum(sums: list[Fraction], share: float | None = None) -> Fraction | None:
    """The sum of a full bar of the page, from the sums of its sure bars (bar_sums of each system): the sum that most
    of them have, or None where the bars of the page are not as long as each other (see BAR_FULL). With `share`, the
    share of the sure bars that must have that sum (see BAR_OVER)."""
    if BAR_FULL is None or len(sums) < BAR_FULL[1]:
        return None
    best = max(set(sums), key=sums.count)
    return best if sums.count(best) >= (BAR_FULL[0] if share is None else share) * len(sums) else None


def merge_close_clusters(clusters: list[dict], space: float) -> list[dict]:
    """Second-pass order-preserving merge for adjacent disjoint-staff clusters within 1.45 * space."""
    if len(clusters) < 2:
        return clusters
    max_dx = 1.45 * space
    max_span = 1.65 * space
    merged = True
    while merged:
        merged = False
        best_pair = None
        best_dx = max_dx + 1.0
        staves_of = [{c[1] for c in cl['cells']} for cl in clusters]
        for i in range(len(clusters) - 1):
            dx = abs(clusters[i + 1]['x'] - clusters[i]['x'])
            if dx > max_dx or (staves_of[i] & staves_of[i + 1]):
                continue
            comb = clusters[i]['cells'] + clusters[i + 1]['cells']
            xs = [c[0] for c in comb]
            if max(xs) - min(xs) > max_span:
                continue
            if i > 0 and not (staves_of[i - 1] & staves_of[i]) and abs(clusters[i]['x'] - clusters[i - 1]['x']) <= dx:
                continue
            if i + 2 < len(clusters) and not (staves_of[i + 1] & staves_of[i + 2]) and abs(clusters[i + 2]['x'] - clusters[i + 1]['x']) < dx:
                continue
            if dx < best_dx:
                best_dx = dx
                best_pair = i
        if best_pair is not None:
            i = best_pair
            comb = clusters[i]['cells'] + clusters[i + 1]['cells']
            clusters[i] = {
                'x': sum(c[0] for c in comb) / len(comb),
                'cells': comb,
            }
            clusters.pop(i + 1)
            merged = True
    return clusters


def _bar_steps(plans: dict[int, list[list[list[dict]]]], bars: dict[int, list[float]], space: float,
               rests: list[dict] | None, full: Fraction | None = None, steady: Fraction | None = None):
    """The steps of each bar of one system, for agree_lengths: (votes, resting, spans, sure). `votes` holds for each
    step from one column to the next the lengths that the voices say and how many say each; `resting` the votes of
    the voices with a rest after their note; `spans` each voice's notes as (first step, step after the last, notes,
    length, whether a rest follows); `sure` the length of each step that is sure, or None. `full` is the sum of a
    full bar of the page, or None (see BAR_FULL)."""
    xs = sorted(x for index in plans for x in bars.get(index, []))
    groups = []
    for x in xs:
        if groups and x - groups[-1][-1] <= space:
            groups[-1].append(x)
        else:
            groups.append([x])
    edges = [sum(group) / len(group) for group in groups]
    cells = {}
    for index, measures in plans.items():
        for measure in measures:
            for column in measure:
                x = sorted(event['x'] for event in column)[len(column) // 2]
                cells.setdefault(sum(1 for edge in edges if edge < x), []).append((x, index, column))
    for bar, group in cells.items():
        group.sort(key=lambda cell: cell[0])
        pauses = [rest for rest in rests or [] if REST_SPAN is not None and sum(1 for edge in edges if edge < rest['x']) == bar]
        clusters = []
        for x, index, column in group:
            best = None
            for cluster in clusters[-2:]:
                if all(other[1] != index for other in cluster['cells']) and abs(cluster['x'] - x) <= ACROSS * space \
                        and (best is None or abs(cluster['x'] - x) < abs(best['x'] - x)):
                    best = cluster
            if best is None:
                clusters.append({'x': x, 'cells': [(x, index, column)]})
            else:
                best['cells'].append((x, index, column))
                best['x'] = sum(cell[0] for cell in best['cells']) / len(best['cells'])
        clusters = merge_close_clusters(clusters, space)
        where = {}
        for number, cluster in enumerate(clusters):
            for x, index, column in cluster['cells']:
                for voice in sorted({event['voice'] for event in column}):
                    where.setdefault((index, voice), []).append((number, [event for event in column if event['voice'] == voice]))
        count = len(clusters)
        votes = [dict() for _ in range(count)]
        resting = [dict() for _ in range(count)]      # of these votes, the ones of the voices with a rest after the note
        spans = []
        for (index, voice), sequence in where.items():
            for (number, events), (following, after) in zip(sequence, sequence[1:] + [(count, None)]):
                length = min(event['length'] for event in events)
                # A rest of this voice between the note and the voice's next note (or the end of the bar).
                apart = REST_SPAN[0] * space if pauses else 0
                begin = max(event['x'] for event in events) + apart
                end = min(event['x'] for event in after) - apart if after else float('inf')
                pause = any(rest['staff'] == index and begin < rest['x'] < end
                            and not (voice == 1 and rest['middle'] >= REST_SPAN[1])
                            and not (voice == 2 and rest['middle'] <= -REST_SPAN[1]) for rest in pauses)
                spans.append((number, following, events, length, pause))
                if following == number + 1:
                    votes[number][length] = votes[number].get(length, 0) + 1
                    if pause:
                        resting[number][length] = resting[number].get(length, 0) + 1
        for at, (number, following, events, length, pause) in enumerate(spans):
            # A hollow head with the ink of a printed flag (symbols.RING_FLAG): the copy burnt out a filled head, where
            # another voice of the step says the length that the flag gives.
            short = length / 4
            if following == number + 1 and votes[number].get(short) \
                    and all(event['head'].get('hollow') and event['length'] == length
                            and ('up' if event['voice'] == 1 else 'down') in event['head'].get('flag_ink', ())
                            for event in events):
                for event in events:
                    event['length'] = short
                    event['agreed'] = True
                votes[number][length] -= 1
                if not votes[number][length]:
                    del votes[number][length]
                votes[number][short] += 1
                if pause:
                    resting[number][length] -= 1
                    if not resting[number][length]:
                        del resting[number][length]
                    resting[number][short] = resting[number].get(short, 0) + 1
                spans[at] = (number, following, events, short, pause)
        # Heavy ink closes the thin white slit of half notes sitting directly on a staff line.
        # When a step has at least one crisp hollow half-note vote and every quarter-note vote at
        # that step sits directly on a staff line (undotted, unflagged), promote those votes to half notes.
        for step in range(count):
            if not (votes[step].get(Fraction(2)) and votes[step].get(Fraction(1))):
                continue
            step_spans = [(at, sp_item) for at, sp_item in enumerate(spans)
                          if sp_item[0] == step and sp_item[1] == step + 1]
            has_crisp_half = any(
                sp_item[3] == Fraction(2) and all(not ev.get('rest') and _crisp_hollow(ev['head']) for ev in sp_item[2])
                for _, sp_item in step_spans
            )
            quarter_spans = [(at, sp_item) for at, sp_item in step_spans if sp_item[3] == Fraction(1)]
            if has_crisp_half and quarter_spans and all(
                all(
                    _online_plain_quarter(ev)
                    and not (
                        not ev['head'].get('crisp_page')
                        and ev['head'].get('notenet') is not None
                        and float(ev['head']['notenet']['kind'][0]) >= 0.92
                        and float(ev['head']['notenet']['kind'][1]) <= 0.05
                    )
                    for ev in sp_item[2]
                )
                for _, sp_item in quarter_spans
            ):
                for at, (number, following, events, length, pause) in quarter_spans:
                    for event in events:
                        event['length'] = Fraction(2)
                        event['head']['hollow'] = True
                        event['agreed'] = True
                    votes[step][Fraction(1)] -= 1
                    if not votes[step][Fraction(1)]:
                        del votes[step][Fraction(1)]
                    votes[step][Fraction(2)] = votes[step].get(Fraction(2), 0) + 1
                    if pause:
                        resting[step][Fraction(1)] -= 1
                        if not resting[step][Fraction(1)]:
                            del resting[step][Fraction(1)]
                        resting[step][Fraction(2)] = resting[step].get(Fraction(2), 0) + 1
                    spans[at] = (number, following, events, Fraction(2), pause)
        if SLIT_SPAN:
            for at, (number, following, events, length, pause) in enumerate(spans):
                # A half note on a line whose slit the print closed but for a speck (see SLIT_SPAN).
                if following > number + 1 and not pause and length in (Fraction(1), Fraction(3, 2)) \
                        and all(event['head'].get('slit') and event['length'] == length for event in events) \
                        and all(votes[step] for step in range(number, following)) \
                        and sum((max(votes[step], key=votes[step].get) for step in range(number, following)),
                                Fraction(0)) >= SLIT_SPAN * length:
                    for event in events:
                        event['length'] = 2 * length
                        event['head']['hollow'] = True
                        event['agreed'] = True
                    spans[at] = (number, following, events, 2 * length, pause)
        sure = [None] * count
        for number in range(count):
            if votes[number]:
                best = max(votes[number], key=votes[number].get)
                if votes[number][best] >= AGREE and votes[number][best] > sum(votes[number].values()) - votes[number][best]:
                    sure[number] = best
        if SPAN_VOTE:
            _span_votes(votes, spans, sure, resting)
        _fill_bar(votes, spans, sure, resting, full)       # before the tie of quarters and halves is settled for the halves
        for number in range(count):
            if sure[number] is None and AGREE_HOLLOW and len(votes[number]) == 2 and votes[number].get(Fraction(1), 0) >= AGREE \
                    and votes[number].get(Fraction(1)) == votes[number].get(Fraction(2)):
                # Only settle a 2-vs-2 quarter/half tie for quarter when ZERO half-note voters are confirmed
                # hollow by NoteNet (photocopy-hollowed circles), never when real hollow half notes are present.
                p0_sum = p1_sum = 0.0
                n_nn = 0
                any_real_half = False
                for s_num, s_fol, s_evs, s_len, _ in spans:
                    if s_num == number and s_fol == number + 1 and s_len in (Fraction(1), Fraction(2)):
                        for ev in s_evs:
                            nn = None if ev.get('rest') else ev['head'].get('notenet')
                            if nn is not None:
                                p0_sum += float(nn['kind'][0])
                                p1_sum += float(nn['kind'][1])
                                n_nn += 1
                                if s_len == Fraction(2) and float(nn['kind'][1]) >= 0.65:
                                    any_real_half = True
                sure[number] = Fraction(1) if (not any_real_half and n_nn >= 2 and p0_sum > p1_sum + 0.50) else Fraction(2)
        if SPAN_VOTE:
            _span_votes(votes, spans, sure, resting)
        _fill_bar(votes, spans, sure, resting, full)
        # When a stemless whole-note span covers exactly two sure steps totaling 3 (one half + one quarter)
        # and every voice at the quarter step sits directly on a staff line (slit ink-closed), restore it to a half.
        for number, following, events, length, pause in spans:
            if following != number + 2 or pause or length != Fraction(4):
                continue
            if not all(not ev.get('rest') and ev['stem_x'] is None and ev['head'].get('hollow') for ev in events):
                continue
            s0, s1 = sure[number], sure[number + 1]
            if {s0, s1} != {Fraction(1), Fraction(2)}:
                continue
            q_step = number if s0 == Fraction(1) else number + 1
            if full is not None and all(v is not None for v in sure) and sum(sure, Fraction(0)) == full:
                continue
            q_spans = [sp_item for sp_item in spans if sp_item[0] == q_step and sp_item[1] == q_step + 1]
            if q_spans and all(all(_online_plain_quarter(ev) for ev in sp_item[2]) for sp_item in q_spans):
                sure[q_step] = Fraction(2)
        _trim_bar(votes, sure, steady)
        _restore_eighth_dot(votes, spans, sure, full)
        yield votes, resting, spans, sure


def _restore_eighth_dot(votes: list[dict], spans: list[tuple], sure: list, full: Fraction | None) -> None:
    """Restore a visible dot before a sixteenth when the dot completes the bar."""
    sixteenth = Fraction(1, 4)
    dotted = Fraction(3, 4)
    if sixteenth not in sure or None in sure:
        return
    total = sum(sure) + sixteenth
    if total != full and (full is not None or total % 1):
        return
    candidates = [
        i for i, value in enumerate(sure[:-1])
        if value == Fraction(1, 2) and sure[i + 1] == sixteenth
        and dotted in votes[i] and votes[i + 1].get(sixteenth, 0) >= AGREE
        and sum(sure[:i]) % 1 == 0
    ]
    if len(candidates) != 1:
        return
    step, = candidates
    if full is None:
        # The first pass uses these lengths to estimate the meter. Require independent dot evidence.
        heads = [e['head'] for start, stop, events, _, _ in spans if start == step and stop == step + 1
                 for e in events if not e.get('rest')]
        if len(heads) < 3 or any((h.get('notenet') or {}).get('dot', (1, 0))[1] < 0.98 for h in heads):
            return
    if any(start == step and stop == step + 1 and length == dotted and not pause
           and any(e['head'].get('dot_sure') for e in events if not e.get('rest'))
           for start, stop, events, length, pause in spans):
        sure[step] = dotted


def _trim_bar(votes: list[dict], sure: list, full: Fraction | None) -> None:
    """A bar that is longer than the full bars of the page, with all of its steps sure: the one step where the
    length of another voice makes the bar full was settled for the wrong side (see BAR_OVER)."""
    if full is None or not sure or any(value is None for value in sure):
        return
    total = sum(sure, Fraction(0))
    if total <= full:
        return
    ways = [(number, value) for number in range(len(sure)) for value in votes[number]
            if value != sure[number] and total - sure[number] + value == full]
    if len(ways) == 1:
        sure[ways[0][0]] = ways[0][1]


def _fill_bar(votes: list[dict], spans: list[tuple], sure: list, resting: list[dict], full: Fraction | None) -> None:
    """A bar with one open step is as long as the full bars of the page: the open step is what is left of their sum,
    when a voice of the step says that length (see BAR_FULL). The long notes are asked again then."""
    opened = [number for number, value in enumerate(sure) if value is None]
    if full is None or len(opened) != 1:
        return
    left = full - sum((value for value in sure if value is not None), Fraction(0))
    if left > 0 and left in votes[opened[0]]:
        sure[opened[0]] = left
        if SPAN_VOTE:
            _span_votes(votes, spans, sure, resting)


def _leans(votes: list[dict], resting: list[dict], sure: list, step: int) -> bool:
    """Whether the sure length of a step leans on voices that rest after their note (see REST_SPAN): they are as long
    as each other, and the step is longer."""
    value = sure[step]
    return resting[step].get(value, 0) > 0 and votes[step].get(value, 0) - resting[step][value] < AGREE


def _span_votes(votes: list[dict], spans: list[tuple], sure: list, resting: list[dict]) -> None:
    """The long notes vote too (see SPAN_VOTE): fills `sure` for the steps that they decide. `spans` holds for each
    note of a voice (first step, the step of the voice's next note, the events, the length, whether a rest follows),
    and `resting` for each step the votes of the voices with a rest after the note."""
    while True:
        more = {}
        for number, following, events, length, pause in spans:
            open_steps = [step for step in range(number, following) if sure[step] is None]
            if following == number + 1 or not open_steps or pause:
                continue
            if any(sure[step] is not None and _leans(votes, resting, sure, step) for step in range(number, following)):
                continue
            rest = length - sum((sure[step] for step in range(number, following) if sure[step] is not None), Fraction(0))
            if len(open_steps) == 1:
                if rest > 0 and (rest in TYPES or rest / Fraction(3, 2) in TYPES or rest / TRIPLET in TYPES) \
                        and (not SPAN_SIDE or rest in votes[open_steps[0]]):
                    more.setdefault(open_steps[0], {}).setdefault(rest, 0)
                    more[open_steps[0]][rest] += 1
            elif SPAN_SUM and all(len(votes[step]) == 1 for step in open_steps) \
                    and sum((next(iter(votes[step])) for step in open_steps), Fraction(0)) == rest:
                for step in open_steps:       # the long note is as long as its open steps say together
                    value = next(iter(votes[step]))
                    more.setdefault(step, {}).setdefault(value, 0)
                    more[step][value] += 1
        found = False
        for step, extra in more.items():
            tally = dict(votes[step])
            for value, voices in extra.items():
                tally[value] = tally.get(value, 0) + voices
            best = max(tally, key=tally.get)
            if tally[best] >= AGREE and tally[best] > sum(tally.values()) - tally[best] and best in extra:
                sure[step] = best
                found = True
        if not found:
            return


def build_staff(staff: dict, heads: list[dict], bars: list[float], clef: str, key: int, space: float,
                measures: list[list[list[dict]]] | None = None,
                rests: list[dict] | None = None,
                cancel_bars: list[float] | None = None,
                measure_keys: list[int] | None = None,
                measure_clefs: list[str] | None = None) -> list[list[dict]]:
    """Builds the bars of a staff with exact onsets, tied barline accidentals, and optional rests."""
    if measures is None:
        measures = staff_columns(staff, heads, bars, space, rests=rests)
    if measures and measures[0]:
        _c0 = measures[0][0]
        if (_c0 and all(e.get('rest') for e in _c0)
                and max(e['length'] for e in _c0) < Fraction(2)
                and len(measures[0]) > 1
                and _c0[0]['x'] < staff['x0'] + (3.2 + 0.9 * abs(key)) * space):
            _later_notes = [e for col in measures[0][1:] for e in col if not e.get('rest')]
            if _later_notes and min(e['x'] for e in _later_notes) - _c0[0]['x'] >= 3.0 * space:
                _v_sums = [
                    sum((min(e['length'] for e in col if not e.get('rest') and e['voice'] == v)
                         for col in measures[0][1:] if any(not e.get('rest') and e['voice'] == v for e in col)), Fraction(0))
                    for v in (1, 2)
                ]
                _active = [s for s in _v_sums if s > 0]
                _r_len = max(e['length'] for e in _c0)
                _other_sums = [
                    sum((min(e['length'] for e in col if e['voice'] == v)
                         for col in bar_cols if any(e['voice'] == v for e in col)), Fraction(0))
                    for bar_cols in measures[1:]
                    for v in (1, 2)
                    if any(e['voice'] == v for col in bar_cols for e in col)
                ]
                if _active and any(
                    s >= Fraction(4) and s.denominator == 1
                    and (_r_len < Fraction(1)
                         or (s + _r_len not in (Fraction(6), Fraction(8), Fraction(12))
                             and (s + _r_len) not in _other_sums))
                    for s in _active
                ):
                    measures = [measures[0][1:], *measures[1:]]
    base = key_alters(key)
    out = []
    tied_alters: dict[tuple[int, tuple[int, int]], int] = {}
    active_ties: dict[tuple[int, tuple[int, int]], tuple[int, dict]] = {}
    is_barless_staff = (
        key == 0
        and len(measures) == 1
        and len(measures[0]) >= 10
        and sum(1 for col in measures[0] if len(col) >= 2) >= 6
    )
    for bi_bar, columns in enumerate(measures):
        if measure_clefs is not None and measure_clefs[bi_bar] != clef:
            # Keep the pitch of a tie when a new clef changes the staff position.
            new = measure_clefs[bi_bar]
            shift = MIDDLE[clef] - MIDDLE[new]
            tied_alters = {(v, (step, p + shift)): a for (v, (step, p)), a in tied_alters.items()}
            active_ties = {(v, (step, p + shift)): t for (v, (step, p)), t in active_ties.items()}
            clef = new
        if measure_keys is not None:
            base = key_alters(measure_keys[bi_bar])
        for step, sign in staff.get('key_accidentals', {}).items():
            # A nontraditional signature can have an A flat without a B flat or an E flat.
            base[STEPS.index(step)] = ACCIDENTAL_ALTERS[sign]
        incoming_ties = dict(active_ties)
        if bi_bar > 0 and incoming_ties and columns:
            c0_all = [e for e in columns[0] if not e.get('rest')]
            vs_bar = {e['voice'] for col in columns for e in col if not e.get('rest')}
            if len(vs_bar) == 1 and len(c0_all) >= 2:
                v_only = next(iter(vs_bar))
                move_tied = [
                    e for e in c0_all
                    if e['head'].get('tie_stop')
                    and (3 - v_only, ((MIDDLE[clef] + e['place']) % 7, e['place'])) in incoming_ties
                    and (v_only, ((MIDDLE[clef] + e['place']) % 7, e['place'])) not in incoming_ties
                ]
                keep_tied = [e for e in c0_all if e not in move_tied]
                if move_tied and keep_tied and (
                    (v_only == 1 and max(e['place'] for e in move_tied) < min(e['place'] for e in keep_tied))
                    or (v_only == 2 and min(e['place'] for e in move_tied) > max(e['place'] for e in keep_tied))
                ):
                    for e in move_tied:
                        e['voice'] = 3 - v_only
        # Split same-voice polyphonic columns where one voice sustains (either a hollow >=2 note under/over
        # faster filled notes, or a tied note held across consecutive columns while another pitch moves).
        for ci, col in enumerate(columns):
            notes_c = [e for e in col if not e.get('rest')]
            vs_c = {e['voice'] for e in notes_c}
            if len(notes_c) >= 2 and len(vs_c) == 1 and ci + 1 < len(columns):
                v = next(iter(vs_c))
                hollows = [e for e in notes_c if e['head'].get('hollow') and e['length'] >= Fraction(2)]
                filleds = [e for e in notes_c if not e['head'].get('hollow') and e['length'] < Fraction(2)]
                if hollows and filleds:
                    if min(e['place'] for e in filleds) > max(e['place'] for e in hollows):
                        for e in (filleds if v == 2 else hollows):
                            e['voice'] = 3 - v
                    elif min(e['place'] for e in hollows) > max(e['place'] for e in filleds):
                        for e in (hollows if v == 2 else filleds):
                            e['voice'] = 3 - v
            elif len(notes_c) >= 3 and vs_c == {1, 2}:
                for v in (1, 2):
                    v_notes = [e for e in notes_c if e['voice'] == v]
                    o_notes = [e for e in notes_c if e['voice'] == 3 - v]
                    hollows = [e for e in v_notes if e['head'].get('hollow') and e['length'] >= Fraction(2)]
                    filleds = [e for e in v_notes if not e['head'].get('hollow') and e['length'] < Fraction(2)]
                    if (hollows and filleds and len(hollows) + len(filleds) == len(v_notes)
                            and o_notes and all(e['head'].get('hollow') and e['length'] == hollows[0]['length'] for e in o_notes)):
                        if v == 1 and max(e['place'] for e in hollows) < min(e['place'] for e in filleds) \
                                and max(e['place'] for e in o_notes) < min(e['place'] for e in filleds):
                            for e in hollows:
                                e['voice'] = 2
                            break
                        if v == 2 and min(e['place'] for e in hollows) > max(e['place'] for e in filleds) \
                                and min(e['place'] for e in o_notes) > max(e['place'] for e in filleds):
                            for e in hollows:
                                e['voice'] = 1
                            break
        for ci in range(len(columns) - 1):
            c0 = [e for e in columns[ci] if not e.get('rest')]
            c1 = [e for e in columns[ci + 1] if not e.get('rest')]
            if len(c0) >= 2 and len(c1) >= 2:
                vs0 = {e['voice'] for e in c0}
                vs1 = {e['voice'] for e in c1}
                if len(vs0) == 1 and vs0 == vs1:
                    v = next(iter(vs0))
                    tied_pls = {
                        e0['place'] for e0 in c0
                        if e0['head'].get('tie_start') and any(e1['place'] == e0['place'] and e1['head'].get('tie_stop') for e1 in c1)
                    }
                    if tied_pls:
                        if v == 2:
                            hold_top = max(tied_pls)
                            move0 = [e for e in c0 if e['place'] > hold_top]
                            move1 = [e for e in c1 if e['place'] > hold_top]
                        else:
                            hold_bot = min(tied_pls)
                            move0 = [e for e in c0 if e['place'] < hold_bot]
                            move1 = [e for e in c1 if e['place'] < hold_bot]
                        if move0 and move1 and any(e0['place'] != e1['place'] for e0 in move0 for e1 in move1):
                            for e in move0 + move1:
                                e['voice'] = 3 - v
        # When a bar has both voices sharing a dual-stem dotted unison head (e.g. Soprano 3/2 + Alto 1),
        # undot the over-summing voice if its total bar sum exceeds the partner voice's sum by exactly the dot value.
        if any(any(e['voice'] == 1 for e in col) for col in columns) and any(any(e['voice'] == 2 for e in col) for col in columns):
            sum1 = sum((min(e['length'] for e in col if e['voice'] == 1) for col in columns if any(e['voice'] == 1 for e in col)), Fraction(0))
            sum2 = sum((min(e['length'] for e in col if e['voice'] == 2) for col in columns if any(e['voice'] == 2 for e in col)), Fraction(0))
            if sum1 != sum2:
                over_v = 2 if sum2 > sum1 else 1
                under_v = 1 if over_v == 2 else 2
                diff = abs(sum2 - sum1)
                for ci, col in enumerate(columns):
                    v_over = [e for e in col if e['voice'] == over_v and not e.get('rest')]
                    v_under = [e for e in col if e['voice'] == under_v and not e.get('rest')]
                    if len(v_over) == 1 and len(v_under) == 1 and v_over[0]['head'] is v_under[0]['head']:
                        ln = v_over[0]['length']
                        if ln == v_under[0]['length'] and ln in (Fraction(3, 2), Fraction(3)) and ln * Fraction(1, 3) == diff:
                            # Confirm the over-summing voice actually advances strictly earlier after this unison.
                            next_over = next((j for j in range(ci + 1, len(columns)) if any(e['voice'] == over_v for e in columns[j])), None)
                            next_under = next((j for j in range(ci + 1, len(columns)) if any(e['voice'] == under_v for e in columns[j])), None)
                            if next_over is not None and next_under is not None and next_over < next_under:
                                over_col = columns[next_over]
                                under_col = columns[next_under]
                                if all(e['voice'] == over_v for e in over_col) and all(e['voice'] == under_v for e in under_col):
                                    lo_len = min(e['length'] for e in over_col)
                                    lu_len = min(e['length'] for e in under_col)
                                    undot = ln * Fraction(2, 3)
                                    if undot + lo_len == ln + lu_len:
                                        v_over[0]['length'] = undot
                                        break
                else:
                    # Faded eighth-note flag in a 4/4 polyphonic bar: when the partner voice sums to 4 beats
                    # and the over-summing voice sums to 4.5 beats with a unique plain quarter note flanked on
                    # both sides by eighth notes ([..., 1/2, 1, 1/2, ...]), restore that missed eighth flag (1 -> 1/2).
                    if staff.get('_printed_photocopy', True) and min(sum1, sum2) == Fraction(4) and diff == Fraction(1, 2):
                        ov_seq = [
                            [e for e in col if e['voice'] == over_v and not e.get('rest')]
                            for col in columns
                            if any(e['voice'] == over_v for e in col)
                        ]
                        flanked_q = [
                            ov_seq[k][0]
                            for k in range(1, len(ov_seq) - 1)
                            if len(ov_seq[k]) == 1
                            and ov_seq[k][0]['length'] == Fraction(1)
                            and not ov_seq[k][0]['head'].get('dot')
                            and ov_seq[k - 1] and min(e['length'] for e in ov_seq[k - 1]) == Fraction(1, 2)
                            and ov_seq[k + 1] and min(e['length'] for e in ov_seq[k + 1]) == Fraction(1, 2)
                        ]
                        if len(flanked_q) == 1:
                            flanked_q[0]['length'] = Fraction(1, 2)
        free = dict.fromkeys((1, 2, 3), Fraction(0))
        last_onset, last_shortest = None, None
        notes = []
        alters = dict(base)
        next_tied: dict[tuple[int, tuple[int, int]], int] = {}
        prev_col_x: float | None = None
        for column in columns:
            col_x0 = min(float(e['x']) for e in column)
            if cancel_bars and prev_col_x is not None and any(prev_col_x < bx < col_x0 for bx in cancel_bars):
                tied_alters.update(next_tied)
                alters = dict(base)
                next_tied = {}
            prev_col_x = max(float(e['x']) for e in column)
            onset = max(free[voice] for voice in {event['voice'] for event in column})
            if last_onset is not None and onset <= last_onset:
                onset = last_onset + last_shortest
            for voice in {event['voice'] for event in column}:
                lengths = [event['length'] for event in column if event['voice'] == voice]
                free[voice] = onset + min(lengths)
                for event in column:
                    if event['voice'] != voice:
                        continue
                    length = event['length']
                    if event.get('rest'):
                        notes.append({'onset': onset, 'length': length, 'voice': voice, 'x': event['x'], 'rest': True})
                        continue
                    # Each head keeps its own length: a head of the other voice whose stem was not found stands in
                    # this voice's column too.
                    name = (MIDDLE[clef] + event['place']) % 7
                    pitch_key = (name, event['place'])
                    tie_key = (voice, pitch_key)
                    sign = event['head'].get('sign')
                    tie_stop = bool(event['head'].get('tie_stop'))
                    tie_start = bool(event['head'].get('tie_start'))
                    slur_stop = bool(event['head'].get('slur_stop'))
                    slur_start = bool(event['head'].get('slur_start'))
                    if sign is not None:
                        alters[pitch_key] = sign
                        alter = sign
                    elif tie_stop and tie_key in tied_alters and pitch_key not in alters:
                        # Carry the accidental of a note tied across the barline without changing later untied notes.
                        alter = tied_alters[tie_key]
                    elif tie_stop and event['head'].get('tied_alter') is not None and pitch_key not in alters:
                        # Carry the accidental of a note tied across a system break or page turn.
                        alter = int(event['head']['tied_alter'])
                    else:
                        alter = alters.get(pitch_key, alters.get(name, 0))
                    if tie_stop and tie_key in active_ties:
                        prev_alter, prev_note = active_ties[tie_key]
                        if alter != prev_alter:
                            # Notes on the same diatonic place with differing accidentals cannot be tied.
                            prev_note['tie_start'] = False
                            tie_stop = False
                    step, alter, octave, midi = pitch_of(event['place'], clef, alter)
                    note = {'onset': onset, 'length': length, 'voice': voice, 'step': step, 'alter': alter,
                            'octave': octave, 'midi': midi, 'x': event['x'], 'place': event['place'],
                            'head': event['head'], 'agreed': bool(event.get('agreed')),
                            'tie_start': tie_start,
                            'tie_stop': tie_stop,
                            'slur_start': slur_start,
                            'slur_stop': slur_stop,
                            'votes': event.get('votes')}
                    if sign in ACCIDENTALS:
                        note['accidental'] = event['head'].get('accidental', ACCIDENTALS[sign])
                        if 'unison_cue_x' in event['head']:
                            note['unison_cue_x'] = event['head']['unison_cue_x']
                        if event['head'].get('parentheses'):
                            note['parentheses'] = True
                    if tie_start:
                        next_tied[tie_key] = alter
                        active_ties[tie_key] = (alter, note)
                    else:
                        next_tied.pop(tie_key, None)
                        active_ties.pop(tie_key, None)
                    notes.append(note)
            last_onset = onset
            last_shortest = min(event['length'] for event in column)
            if is_barless_staff:
                col_pks = {
                    ((MIDDLE[clef] + ev['place']) % 7, ev['place'])
                    for ev in column if not ev.get('rest')
                }
                for pk in [k for k in alters if isinstance(k, tuple) and k not in col_pks]:
                    del alters[pk]
        # Clear impossible mid-bar dangling ties (where a voice's tie_start is followed in the same bar
        # by a non-matching event/onset of the same voice, or its tie_stop has no matching tie_start before it).
        by_v: dict[int, list[dict]] = {}
        for _n in notes:
            if not _n.get('rest'):
                by_v.setdefault(_n['voice'], []).append(_n)
        for _v, _vns in by_v.items():
            _v_ons = sorted({n['onset'] for n in _vns})
            for _n in _vns:
                if _n.get('tie_start'):
                    _nxt_ons = [o for o in _v_ons if o > _n['onset']]
                    if _nxt_ons and _n['onset'] + _n['length'] <= _nxt_ons[0]:
                        if not any(m['onset'] == _nxt_ons[0] and m['midi'] == _n['midi'] and m.get('tie_stop') for m in _vns):
                            _n['tie_start'] = False
                if _n.get('tie_stop'):
                    _prv_ons = [o for o in _v_ons if o < _n['onset']]
                    if _prv_ons:
                        _po = _prv_ons[-1]
                        if any(m['onset'] == _po and m['onset'] + m['length'] <= _n['onset'] for m in _vns) \
                                and not any(m['onset'] == _po and m['midi'] == _n['midi'] and m.get('tie_start') for m in _vns):
                            _n['tie_stop'] = False
                    elif _n['onset'] > Fraction(0):
                        _n['tie_stop'] = False
        # Reconcile cross-bar ties between consecutive bars on this staff (`bi_bar > 0`).
        # Only preserve a downbeat tie (onset == 0) when both voice and pitch/alter match across the barline,
        # reconciling voice IDs on safe chord/single-voice transitions so MusicXML and ABC ties stay balanced.
        if bi_bar > 0:
            matched_in: set[tuple[int, tuple[int, int]]] = set()
            downbeat_stops = [
                _n for _n in notes
                if not _n.get('rest') and _n.get('tie_stop') and _n['onset'] == Fraction(0)
            ]
            for _n in downbeat_stops:
                _pk = ((MIDDLE[clef] + _n['place']) % 7, _n['place'])
                _tk = (_n['voice'], _pk)
                if _tk in incoming_ties and _n['alter'] == incoming_ties[_tk][0]:
                    matched_in.add(_tk)
            for _n in downbeat_stops:
                _pk = ((MIDDLE[clef] + _n['place']) % 7, _n['place'])
                _tk = (_n['voice'], _pk)
                if _tk in matched_in:
                    continue
                _v_curr = _n['voice']
                _v_prev = 3 - _v_curr
                _tk_alt = (_v_prev, _pk)
                if _tk_alt not in incoming_ties or _tk_alt in matched_in:
                    continue
                _prev_alter, _prev_n = incoming_ties[_tk_alt]
                if _n['alter'] != _prev_alter:
                    continue
                _prev_bar = out[-1] if out else []
                _moved = False
                # Case 1: `_prev_n` is in a split chord at `p_ons` where `_v_curr` also has a same-length note
                # and another `_v_prev` note stays at `p_ons` (so neither voice loses its rhythm).
                if _prev_bar and not _prev_n.get('tie_stop'):
                    _p_ons, _p_len = _prev_n['onset'], _prev_n['length']
                    if (any(x is not _prev_n and not x.get('rest') and x['onset'] == _p_ons
                            and x['voice'] == _v_prev and x['length'] == _p_len for x in _prev_bar)
                            and any(not x.get('rest') and x['onset'] == _p_ons
                                    and x['voice'] == _v_curr and x['length'] == _p_len for x in _prev_bar)
                            and not any(not x.get('rest') and x['onset'] == _p_ons
                                        and x['voice'] == _v_curr and x['place'] == _prev_n['place'] for x in _prev_bar)):
                        _prev_n['voice'] = _v_curr
                        incoming_ties[_tk] = incoming_ties.pop(_tk_alt)
                        matched_in.add(_tk)
                        _moved = True
                # Case 2: `_n` is in a split downbeat chord in `notes` where `_v_prev` also has a same-length note
                # and another `_v_curr` note stays at onset 0.
                if (not _moved
                        and any(x is not _n and not x.get('rest') and x['onset'] == Fraction(0)
                                and x['voice'] == _v_curr and x['length'] == _n['length'] for x in notes)
                        and any(not x.get('rest') and x['onset'] == Fraction(0)
                                and x['voice'] == _v_prev and x['length'] == _n['length'] for x in notes)
                        and not any(not x.get('rest') and x['onset'] == Fraction(0)
                                    and x['voice'] == _v_prev and x['place'] == _n['place'] for x in notes)):
                    _n['voice'] = _v_prev
                    if _n.get('tie_start'):
                        if _tk in next_tied:
                            next_tied[_tk_alt] = next_tied.pop(_tk)
                        if _tk in active_ties:
                            active_ties[_tk_alt] = active_ties.pop(_tk)
                    matched_in.add(_tk_alt)
                    _moved = True
                # Case 3: `curr_bar` is single-voice (`{_v_curr}`) with no same-voice matched incoming ties.
                if not _moved and not matched_in and {x['voice'] for x in notes} == {_v_curr}:
                    for _x in notes:
                        _x['voice'] = _v_prev
                    next_tied = {(_v_prev if k[0] == _v_curr else k[0], k[1]): v for k, v in next_tied.items()}
                    active_ties = {(_v_prev if k[0] == _v_curr else k[0], k[1]): v for k, v in active_ties.items()}
                    for _dn in downbeat_stops:
                        _dpk = ((MIDDLE[clef] + _dn['place']) % 7, _dn['place'])
                        _dtk = (_v_prev, _dpk)
                        if _dtk in incoming_ties and _dn['alter'] == incoming_ties[_dtk][0]:
                            matched_in.add(_dtk)
                    _moved = True
                # Case 4: `prev_bar` is single-voice (`{_v_prev}`) with no incoming ties of its own.
                if (not _moved and not matched_in and _prev_bar
                        and {x['voice'] for x in _prev_bar} == {_v_prev}
                        and not any(x.get('tie_stop') for x in _prev_bar)):
                    for _x in _prev_bar:
                        _x['voice'] = _v_curr
                    incoming_ties = {(_v_curr if k[0] == _v_prev else k[0], k[1]): v for k, v in incoming_ties.items()}
                    for _dn in downbeat_stops:
                        _dpk = ((MIDDLE[clef] + _dn['place']) % 7, _dn['place'])
                        _dtk = (_v_curr, _dpk)
                        if _dtk in incoming_ties and _dn['alter'] == incoming_ties[_dtk][0]:
                            matched_in.add(_dtk)
            for _n in downbeat_stops:
                _pk = ((MIDDLE[clef] + _n['place']) % 7, _n['place'])
                if (_n['voice'], _pk) not in matched_in:
                    _n['tie_stop'] = False
            for _tk, (_, _prev_n) in incoming_ties.items():
                if _tk not in matched_in:
                    _prev_n['tie_start'] = False
        tied_alters = next_tied
        active_ties = {
            k: v for k, v in active_ties.items()
            if k in next_tied and v[1].get('tie_start')
        }
        out.append(notes)
    return out


_XML_STRIP_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]')


def _clean_xml_text(val: object) -> str:
    return _XML_STRIP_RE.sub('', str(val or ''))


def key_signs(bar: dict) -> dict[str, str]:
    """Replace only the affected signs in a key with arrow accidentals."""
    signs = {STEPS[i]: ACCIDENTALS[alter] for i, alter in key_alters(bar['key']).items()}
    for step, sign in bar.get('key_accidentals', {}).items():
        if (len(step) != 1 or step not in STEPS or sign not in ('flat-up', 'sharp-down')
                or (bar['key'] and (step not in signs or ACCIDENTAL_ALTERS[sign] != ACCIDENTAL_ALTERS[signs[step]]))):
            raise ValueError(f'The accidental {sign!r} on {step} does not agree with the key signature.')
        signs[step] = sign
    return signs


def cancelled_key(bar: dict) -> tuple[int, int]:
    """Return the old fifths and the index of the first printed natural in that key."""
    naturals = bar['key_cancel']
    letters = ''.join(step for step, _ in naturals)
    if not letters or any(len(step) != 1 or not 0 <= octave <= 9 for step, octave in naturals):
        raise ValueError('Invalid pitch in a key cancellation.')
    for sign, order in ((1, 'FCGDAEB'), (-1, 'BEADGCF')):
        if order.startswith(letters):
            return sign * len(letters), 1
        # A shorter key can keep the first signs and cancel only the rest.
        offset = sign * bar['key']
        if offset > 0 and order[offset:].startswith(letters):
            return sign * (offset + len(letters)), offset + 1
    raise ValueError(f'Invalid order of naturals in a key cancellation: {letters!r}.')


def _key_xml(bar: dict) -> str:
    if bar.get('key_cancel'):
        old, first = cancelled_key(bar)
        octaves = ''.join(f'<key-octave number="{i}" cancel="yes">{octave}</key-octave>'
                          for i, (_, octave) in enumerate(bar['key_cancel'], first))
        return f'<key><cancel>{old}</cancel><fifths>{bar["key"]}</fifths>{octaves}</key>'
    if not bar.get('key_accidentals'):
        return f'<key><fifths>{bar["key"]}</fifths></key>'
    signs = ''.join(f'<key-step>{step}</key-step><key-alter>{ACCIDENTAL_ALTERS[sign]}</key-alter>'
                    f'<key-accidental>{sign}</key-accidental>' for step, sign in key_signs(bar).items())
    return f'<key>{signs}</key>'


def _accidental_xml(note: dict) -> str:
    # The pitch alone cannot distinguish a printed natural from an implied natural.
    name = note.get('accidental')
    if not name:
        return ''
    if name not in ACCIDENTAL_ALTERS or ACCIDENTAL_ALTERS[name] != note['alter']:
        raise ValueError(f'The accidental {name!r} does not agree with the pitch.')
    parentheses = ' parentheses="yes"' if note.get('parentheses') else ''
    return f'<accidental{parentheses}>{name}</accidental>'


def _notations_xml(note: dict, chord: bool = False, ties: tuple | list = ()) -> str:
    items = [f'<tied type="{name}"/>' for name in ties]
    if note.get('slur_stop'):
        items.append('<slur type="stop" number="1"/>')
    if note.get('slur_start'):
        items.append('<slur type="start" number="1"/>')
    if note.get('fermata') and not chord:
        items.append('<fermata type="inverted"/>' if note.get('fermata_inverted') else '<fermata/>')
    if note.get('pitch_cue'):
        items.append('<ornaments><tremolo type="single">2</tremolo></ornaments>')
    for item in note.get('accidental_marks', ()):
        name, side = item['mark'], item['placement']
        if name not in ('flat', 'sharp', 'natural') or side not in ('above', 'below'):
            raise ValueError(f'Invalid editorial accidental {item!r}.')
        parens = ' parentheses="yes"' if item.get('parentheses') else ''
        items.append(f'<accidental-mark placement="{side}"{parens}>{name}</accidental-mark>')
    for group, allowed in (('articulations', ARTICULATIONS), ('ornaments', ORNAMENTS)):
        marks = note.get(group)
        if marks:
            if not allowed.issuperset(marks):
                raise ValueError(f'Unknown {group} in {marks!r}.')
            tags = []
            for name in marks:
                side = note.get('mark_placement', {}).get(name)
                if side is not None and side not in ('above', 'below'):
                    raise ValueError(f'Invalid placement {side!r} for {name}.')
                placement = f' placement="{side}"' if side else ''
                if name == 'breath-mark-upbow':
                    tags.append(f'<breath-mark{placement}>upbow</breath-mark>')
                elif name == 'left-angle':
                    tags.append(f'<other-articulation{placement}>&lt;</other-articulation>')
                elif name == 'strong-accent':
                    direction = 'down' if side == 'below' else 'up'
                    tags.append(f'<strong-accent type="{direction}"{placement}/>')
                elif name == 'single-wave':
                    tags.append(f'<other-ornament{placement}>~</other-ornament>')
                elif name == 'tremblement':
                    tags.append(f'<other-ornament{placement} smufl="ornamentTremblementCouperin">'
                                'Tremblement</other-ornament>')
                else:
                    tags.append(f'<{name}{placement}/>')
            items.append(f'<{group}>' + ''.join(tags) + f'</{group}>')
    # MusicXML has no parentheses attribute on a breath mark. Keep the shape on the visible sign.
    for name in note.get('mark_parentheses', ()):
        if name not in ('breath-mark', 'breath-mark-upbow') or name not in note.get('articulations', ()):
            raise ValueError(f'Invalid parenthesized breath mark {name!r}.')
        items.append(f'<other-notation type="single" print-object="no">parenthesized {name}</other-notation>')
    return '<notations>' + ''.join(items) + '</notations>' if items else ''


def _note_xml(note: dict, chord: bool, ticks: int = DIVISIONS) -> str:
    length = note['length']
    # A note of a triplet is drawn as a note one and a half times as long.
    drawn = length / TRIPLET
    triplet = length not in TYPES and length / Fraction(3, 2) not in TYPES and (drawn in TYPES or drawn / Fraction(3, 2) in TYPES)
    if not triplet:
        drawn = length
    dotted = drawn / Fraction(3, 2)
    kind, dot = (TYPES[dotted], True) if dotted in TYPES and drawn not in TYPES else (TYPES.get(drawn), False)
    twice = drawn / Fraction(7, 4)
    if kind is None and twice in TYPES:
        kind, dot = TYPES[twice], 2       # a note with two dots
    parts = ['<note>']
    if chord:
        parts.append('<chord/>')
    parts.append(f"<pitch><step>{note['step']}</step>"
                 + (f"<alter>{note['alter']}</alter>" if note['alter'] else '')
                 + f"<octave>{note['octave']}</octave></pitch>")
    ties = [name for name, key in (('stop', 'tie_stop'), ('start', 'tie_start')) if note.get(key)]
    parts.append(f'<duration>{int(length * ticks)}</duration>' + ''.join(f'<tie type="{name}"/>' for name in ties)
                 + f'<voice>{note["voice"]}</voice>')
    if kind:
        parts.append(f'<type>{kind}</type>')
        if dot:
            parts.append('<dot/>' * int(dot))
    if note.get('accidental'):
        parts.append(_accidental_xml(note))
    if kind and triplet:
        parts.append('<time-modification><actual-notes>3</actual-notes><normal-notes>2</normal-notes></time-modification>')
    parts.append(_notations_xml(note, chord, ties))
    if note.get('lyrics'):
        for verse, text, syll in note['lyrics']:
            clean_t = _clean_xml_text(text).strip()
            if not clean_t:
                continue
            syllabic = f'<syllabic>{syll}</syllabic>' if syll else ''
            parts.append(f'<lyric number="{verse}">{syllabic}<text>{escape(clean_t)}</text></lyric>')
    elif note.get('lyric'):
        clean_t = _clean_xml_text(note['lyric']).strip()
        if clean_t:
            syllabic = f'<syllabic>{note["syllabic"]}</syllabic>' if note.get('syllabic') else ''
            parts.append(f'<lyric number="1">{syllabic}<text>{escape(clean_t)}</text></lyric>')
    parts.append('</note>')
    return ''.join(parts)


def _grace_xml(grace: dict) -> str:
    """A grace note takes no time in the bar. A fermata can extend its sound."""
    # A pitch cue has two printed strokes. A grace slash would add a third stroke.
    slash = 'yes' if grace.get('slash', True) and not grace.get('pitch_cue') else 'no'
    kind = '<type size="cue">half</type>' if grace.get('pitch_cue') else '<type>eighth</type>'
    if grace.get('whole_cue'):
        kind = '<type size="cue">whole</type>'
    return (f"<note><grace slash=\"{slash}\"/><pitch><step>{grace['step']}</step>"
            + (f"<alter>{grace['alter']}</alter>" if grace['alter'] else '')
            + f"<octave>{grace['octave']}</octave></pitch><voice>{grace['voice']}</voice>{kind}"
            + _accidental_xml(grace) + _notations_xml(grace) + '</note>')


def direction_text(item: dict) -> str:
    """Preserve a printed direction only when the text identifies the same mark."""
    mark = item['mark']
    default = DIRECTIONS[mark]
    text = item.get('text')
    if not isinstance(text, str) or not text or text == default:
        return default
    from .expression import normalize

    return text if normalize(text, direction=True) == mark else default


def _direction_xml(item: dict, position: Fraction, ticks: int) -> str:
    """Measure the offset from the MusicXML cursor, in divisions."""
    mark = item['mark']
    sound = ''
    default = 'above' if mark in DIRECTIONS or mark == 'metronome' else 'below'
    placement = 'above' if item.get('placement', default) == 'above' else 'below'
    if mark in ('segno', 'coda'):
        symbol = f'<{mark}/>'
    elif mark == 'metronome':
        from .metronome import beat_name, tempo
        name, dotted, beat, speed = tempo(item.get('text', ''))
        dot = '<beat-unit-dot/>' if dotted else ''
        if other := beat_name(speed):
            second_dot = '<beat-unit-dot/>' if speed.endswith('.') else ''
            right = f'<beat-unit>{other}</beat-unit>{second_dot}'
        else:
            right = f'<per-minute>{speed}</per-minute>'
        symbol = f'<metronome><beat-unit>{name}</beat-unit>{dot}{right}</metronome>'
        # MusicXML playback uses quarter notes per minute, regardless of the printed beat.
        if speed.isdigit():
            sound = f'<sound tempo="{float(4 * beat * int(speed)):g}"/>'
    elif mark in DIRECTIONS:
        symbol = f'<words>{escape(_clean_xml_text(direction_text(item)))}</words>'
    elif mark in LEVELS:
        level = f'<{mark}/>'
        if item.get('parentheses'):
            # Keep the native level between two literal symbols in the same direction.
            level = f'<other-dynamics>(</other-dynamics>{level}<other-dynamics>)</other-dynamics>'
        symbol = f'<dynamics>{level}</dynamics>'
    elif mark in WORDS:
        symbol = f'<words>{escape(word_text(item))}</words>'
    elif mark.removesuffix('-stop') in HAIRPINS:
        kind = 'stop' if mark.endswith('-stop') else mark
        number = int(item.get('number', 1))
        symbol = f'<wedge type="{kind}" number="{number}"/>'
    else:
        raise ValueError(f'Unknown score direction {mark!r}.')
    if 'pass_number' in item:
        sound = f'<sound time-only="{int(item["pass_number"])}"/>'
    elif mark == 'repeat' and re.fullmatch(r'[1-9](?:, [1-9])+:', direction_text(item)):
        passes = item['text'][:-1].replace(' ', '')
        sound = f'<sound time-only="{passes}"/>'
    offset = int((item['onset'] - position) * ticks)
    voice = int(item.get('voice', 1))
    return (f'<direction placement="{placement}"><direction-type>{symbol}</direction-type>'
            f'<offset sound="yes">{offset}</offset><voice>{voice}</voice>{sound}</direction>')


def _xml_divisions(bars: list[dict]) -> int:
    # A swell can divide a dotted note in half. Use enough ticks to keep its midpoint exact.
    ticks = DIVISIONS
    for bar in bars:
        for group in ('notes', 'rests', 'dynamics', 'markings'):
            for event in bar.get(group, ()):
                ticks = lcm(ticks, _exp_frac(event['onset']).denominator, _exp_frac(event.get('length', 0)).denominator)
        for field in ('pad_length', 'pad_to'):
            if bar.get(field):
                ticks = lcm(ticks, _exp_frac(bar[field]).denominator)
    return ticks


def _printed_count(text: str) -> int | None:
    """Read an unconditional number of passes. Leave instructions for individual passes as text."""
    label = text.lower().strip().rstrip(':.').strip()
    if label.startswith('(') and label.endswith(')') or label.startswith('[') and label.endswith(']'):
        label = label[1:-1].strip()
    multiplier = re.fullmatch(r'[x×] ?[1-9]\d?|[1-9]\d? ?[x×]', label)
    if multiplier:
        return int(re.search(r'\d+', label)[0])
    match = re.fullmatch(r'(?:(?:(?:sing|sung)(?: first part)?|repeat) )?'
                         r'(?:(twice|thrice)|([a-z]+|[1-9]\d?) times(?: \(final time [a-z ,.-]+\))?)', label)
    if not match:
        return None
    count = match[1] or match[2]
    if count.isdigit():
        return int(count)
    return {'twice': 2, 'thrice': 3, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6,
            'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10}.get(count)


def _repeat_counts(parts: list[list[dict]]) -> dict[int, int]:
    """Apply a shared printed count at the backward repeat, even if the count precedes the first note."""
    counts = {}
    pending = set()
    for index in range(max(map(len, parts), default=0)):
        bars = [part[index] for part in parts if index < len(part)]
        opening = any(bar.get('repeat_forward') for bar in bars)
        closing = any(bar.get('repeat_backward') for bar in bars)
        if opening:
            pending.clear()
        if opening or closing:
            for bar in bars:
                for mark in bar.get('markings', ()):
                    at_repeat = opening if mark['onset'] == 0 else closing
                    if mark['mark'] != 'repeat' or not at_repeat:
                        continue
                    count = _printed_count(mark.get('text') or '')
                    if count is not None:
                        pending.add(count)
        if closing:
            # Alternate endings specify their own pass numbers. A conflicting count is ambiguous.
            if len(pending) == 1 and not any(b.get('ending_stop') or b.get('ending_start') for b in bars):
                counts[index] = next(iter(pending))
            pending.clear()
    return counts


def musicxml(parts: list[list[dict]], title: str = '', names: dict[int, str] | None = None) -> str:
    """MusicXML of a page. `parts` holds one list for each staff of a system from the top (the same staff of every
    system is one part); each entry is a bar: {'notes': [...], 'clef': 'G' | 'G8vb' | 'F', 'key': int}. `names`
    gives a part another name than 'Staff n': the ison that was read from its marks is the part 'Ison'."""
    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
           '"http://www.musicxml.org/dtds/partwise.dtd">',
           '<score-partwise version="4.0">']
    if title:
        clean_title = _clean_xml_text(title)
        if clean_title:
            out.append(f'<work><work-title>{escape(clean_title)}</work-title></work>')
    out.append('<identification><encoding><software>ScoreReader</software></encoding></identification>')
    out.append('<part-list>')
    for number in range(len(parts)):
        name = (names or {}).get(number, f'Staff {number + 1}')
        out.append(f'<score-part id="P{number + 1}"><part-name>{escape(name)}</part-name></score-part>')
    out.append('</part-list>')
    counts = _repeat_counts(parts)
    for number, bars in enumerate(parts):
        out.append(f'<part id="P{number + 1}">')
        shown = None
        ticks = _xml_divisions(bars)
        for index, bar in enumerate(bars or [{'notes': [], 'clef': 'G', 'key': 0}]):
            out.append(f'<measure number="{index + 1}">')
            bar_time = bar.get('time')
            state = (bar['clef'], bar['key'], bar_time, bar.get('key_accidentals'))
            if (state != shown or bar.get('key_cancel') or bar.get('key_repeat')
                    or (index and bars[index - 1].get('courtesy_key'))):
                if bar['clef'] == 'F':
                    sign, line = 'F', 4
                elif bar['clef'] == 'C':
                    sign, line = 'C', 3
                else:
                    sign, line = 'G', 2
                octave = '<clef-octave-change>-1</clef-octave-change>' if bar['clef'] == 'G8vb' else ''
                divisions = f'<divisions>{ticks}</divisions>' if shown is None else ''
                time_xml = ''
                if bar_time is not None and (shown is None or bar_time != shown[2]):
                    beats, beat_type, sym = bar_time
                    sym_attr = f' symbol="{sym}"' if sym else ''
                    time_xml = f'<time{sym_attr}><beats>{beats}</beats><beat-type>{beat_type}</beat-type></time>'
                out.append(f'<attributes>{divisions}{_key_xml(bar)}'
                           f'{time_xml}<clef><sign>{sign}</sign><line>{line}</line>{octave}</clef></attributes>')
                shown = state
            if bar.get('repeat_forward') or bar.get('ending_start'):
                b_parts = ['<barline location="left">']
                if bar.get('repeat_forward'):
                    b_parts.append('<bar-style>heavy-light</bar-style>')
                if bar.get('ending_start'):
                    b_parts.append(f'<ending number="{escape(str(bar["ending_start"]))}" type="start"/>')
                if bar.get('repeat_forward'):
                    b_parts.append('<repeat direction="forward"/>')
                b_parts.append('</barline>')
                out.append(''.join(b_parts))
            # Some importers ignore offsets for hairpins. Write directions at the first voice's event boundaries.
            # Keep them in time order so consecutive hairpins can reuse a number across voices.
            directions = deque(sorted((*bar.get('markings', ()), *bar.get('dynamics', ())),
                                      key=lambda d: (d['onset'], not d['mark'].endswith('-stop'),
                                                     d.get('pass_number', 0))))
            any_written = False
            cur_pos = Fraction(0)
            max_written = Fraction(0)
            bar_voices = sorted(
                {1, 2}
                | {int(note.get('voice', 1)) for note in bar['notes']}
                | {int(rest.get('voice', 1)) for rest in bar.get('rests', [])}
            )
            for voice in bar_voices:
                notes = sorted((note for note in bar['notes'] if int(note.get('voice', 1)) == voice),
                               key=lambda note: (note['onset'], 0 if note.get('rest') else -note['midi']))
                # A printed rest of the voice, where none of its notes sounds (scorereader.reader.REST_VOICE).
                quiet = [rest for rest in bar.get('rests', []) if int(rest.get('voice', 1)) == voice and rest['length'] > 0
                         and not any(note['onset'] < rest['onset'] + rest['length'] and rest['onset'] < note['onset'] + note['length']
                                     for note in notes)]
                if not notes and not quiet:
                    continue
                if any_written and cur_pos > 0:
                    out.append(f'<backup><duration>{int(cur_pos * ticks)}</duration></backup>')
                any_written = True
                position = Fraction(0)
                last_onset = None
                graces = sorted((grace for grace in bar.get('graces', []) if int(grace.get('voice', 1)) == voice),
                                key=lambda grace: (grace['onset'], grace.get('x', 0.0)))
                fermata_onsets = {note['onset'] for note in notes if not note.get('rest') and note.get('fermata')}
                inverted = {note['onset'] for note in notes if note.get('fermata') and note.get('fermata_inverted')
                            and not note.get('rest')}
                for note in sorted(notes + [dict(rest, rest=True) for rest in quiet],
                                   key=lambda note: (note['onset'], 0 if note.get('rest') else -note['midi'])):
                    chord = note['onset'] == last_onset and not note.get('rest')
                    if not chord:
                        if note['onset'] > position:
                            out.append(f'<forward><duration>{int((note["onset"] - position) * ticks)}</duration>'
                                       f'<voice>{voice}</voice></forward>')
                        elif note['onset'] < position:
                            out.append(f'<backup><duration>{int((position - note["onset"]) * ticks)}</duration></backup>')
                        position = note['onset'] + note['length']
                        while directions and directions[0]['onset'] < position:
                            out.append(_direction_xml(directions.popleft(), note['onset'], ticks))
                    while graces and graces[0].get('after') and graces[0]['onset'] <= note['onset']:
                        out.append(_grace_xml(graces.pop(0)))
                    if note.get('rest'):
                        rest_notations = _notations_xml(note)
                        out.append(f'<note><rest/><duration>{int(note["length"] * ticks)}</duration>'
                                   f'<voice>{voice}</voice>{rest_notations}</note>')
                        last_onset = None
                        continue
                    if not chord:
                        while graces and graces[0]['onset'] <= note['onset']:
                            out.append(_grace_xml(graces.pop(0)))
                    emit_note = note
                    if not chord and note['onset'] in fermata_onsets:
                        emit_note = dict(note, fermata=True, fermata_inverted=note['onset'] in inverted)
                    out.append(_note_xml(emit_note, chord, ticks))
                    last_onset = note['onset']
                for grace in graces:
                    if grace.get('after'):
                        out.append(_grace_xml(grace))
                ends = [note['onset'] + note['length'] for note in notes + quiet]
                if voice == 1 and position < max(ends):
                    # Ensure voice 1 advances to the furthest chord end before backing up for subsequent voices.
                    out.append(f'<forward><duration>{int((max(ends) - position) * ticks)}</duration></forward>')
                    position = max(ends)
                cur_pos = position
                max_written = max(max_written, position, max(ends))
                while directions:
                    out.append(_direction_xml(directions.popleft(), cur_pos, ticks))
            while directions:
                out.append(_direction_xml(directions.popleft(), Fraction(0), ticks))
            if not any_written and bar.get('pad_length') and Fraction(bar['pad_length']) > 0:
                out.append(f'<forward><duration>{int(Fraction(bar["pad_length"]) * ticks)}</duration></forward>')
            elif any_written and bar.get('pad_to') and Fraction(bar['pad_to']) > max_written:
                delta_pad = Fraction(bar['pad_to']) - cur_pos
                if delta_pad > 0:
                    out.append(f'<forward><duration>{int(delta_pad * ticks)}</duration></forward>')
            if bar.get('courtesy_key'):
                out.append(f'<attributes>{_key_xml(bar["courtesy_key"])}</attributes>')
            style = bar.get('bar_style')
            if bar.get('repeat_backward') or bar.get('ending_stop') or style in ('dashed', 'light-light', 'tick', 'short'):
                b_parts = ['<barline location="right">']
                if bar.get('repeat_backward'):
                    b_parts.append('<bar-style>light-heavy</bar-style>')
                elif style in ('dashed', 'light-light', 'tick', 'short'):
                    b_parts.append(f'<bar-style>{style}</bar-style>')
                if bar.get('ending_stop'):
                    end_num = escape(str(bar.get('ending_num') or bar.get('ending_start') or '1'))
                    b_parts.append(f'<ending number="{end_num}" type="stop"/>')
                if bar.get('repeat_backward'):
                    times = f' times="{counts[index]}"' if index in counts else ''
                    b_parts.append(f'<repeat direction="backward"{times}/>')
                b_parts.append('</barline>')
                out.append(''.join(b_parts))
            out.append('</measure>')
        out.append('</part>')
    out.append('</score-partwise>')
    return '\n'.join(out) + '\n'


_EXPLODE_REST_DURS: tuple[Fraction, ...] = (
    Fraction(4), Fraction(3), Fraction(2), Fraction(3, 2), Fraction(1),
    Fraction(3, 4), Fraction(1, 2), Fraction(3, 8), Fraction(1, 4),
    Fraction(1, 8), Fraction(1, 16),
)


def _exp_frac(val) -> Fraction:
    return val if isinstance(val, Fraction) else Fraction(val).limit_denominator(192)


def _exp_meter_beats(time_val: tuple | None) -> Fraction:
    if time_val is None:
        return Fraction(4)
    beats, beat_type, _ = time_val
    return Fraction(int(beats) * 4, max(1, int(beat_type)))


def _exp_is_triplet_len(length: Fraction) -> bool:
    val = _exp_frac(length)
    if val <= 0 or val.denominator % 3 != 0:
        return False
    drawn = val * Fraction(3, 2)
    den = drawn.denominator
    return (den & (den - 1)) == 0 and drawn <= Fraction(4) and drawn.numerator in (1, 2, 3, 4, 6, 7, 8)


def _exp_split_rest_span(length: Fraction, prev_is_triplet: bool = False) -> list[Fraction]:
    """Decomposes a positive silent span into valid standard and/or triplet rest durations."""
    rem = _exp_frac(length)
    if rem <= 0:
        return []
    if _exp_is_triplet_len(rem) or rem in _EXPLODE_REST_DURS:
        return [rem]
    out: list[Fraction] = []
    if rem > Fraction(4):
        while rem > Fraction(4):
            out.append(Fraction(4))
            rem -= Fraction(4)
        out.extend(_exp_split_rest_span(rem, prev_is_triplet=False))
        return out
    if rem.denominator % 3 == 0:
        d3 = rem.denominator // 3
        if (d3 & (d3 - 1)) == 0:
            q, r = divmod(rem.numerator, 3)
            main_part = Fraction(q, d3)
            trip_part = Fraction(r, rem.denominator)
            if prev_is_triplet:
                if trip_part > 0:
                    out.extend(_exp_split_rest_span(trip_part))
                if main_part > 0:
                    out.extend(_exp_split_rest_span(main_part))
            else:
                if main_part > 0:
                    out.extend(_exp_split_rest_span(main_part))
                if trip_part > 0:
                    out.extend(_exp_split_rest_span(trip_part))
            return out
    for unit in _EXPLODE_REST_DURS:
        while rem >= unit:
            out.append(unit)
            rem -= unit
    if rem > 0:
        out.append(rem)
    return out


def _copy_note_dict(note: dict) -> dict:
    out = {
        k: (list(v) if k == 'lyrics' and isinstance(v, list) else v)
        for k, v in note.items()
        if k != 'head'
    }
    if out.pop('shared_fermata', False):
        # The original staff displays one sign for all voices that hold this chord.
        out['fermata'] = True
    out['onset'] = _exp_frac(note.get('onset', 0))
    out['length'] = _exp_frac(note['length'])
    out['voice'] = int(note.get('voice', 1))
    out['midi'] = int(note['midi'])
    out['octave'] = int(note['octave'])
    out['alter'] = int(note.get('alter', 0))
    out['step'] = str(note['step']).strip().upper()
    return out


def _note_lyrics_payload(note: dict) -> list[tuple[int, str, str]]:
    if note.get('lyrics'):
        res = []
        for vnum, txt, syll in note['lyrics']:
            clean_t = _clean_xml_text(txt).strip()
            if clean_t:
                res.append((int(vnum), clean_t, str(syll or 'single')))
        if res:
            return res
    if note.get('lyric'):
        clean_t = _clean_xml_text(note['lyric']).strip()
        if clean_t:
            return [(1, clean_t, str(note.get('syllabic') or 'single'))]
    return []


def _set_note_lyrics_payload(note: dict, payload: list[tuple[int, str, str]]) -> None:
    note.pop('lyric', None)
    note.pop('syllabic', None)
    note.pop('lyrics', None)
    if not payload:
        return
    note['lyrics'] = list(payload)
    if len(payload) == 1 and payload[0][0] == 1:
        note['lyric'] = payload[0][1]
        note['syllabic'] = payload[0][2]


def _fill_bar_rests(bar: dict, target_dur: Fraction, src_rests: list[dict] | None = None) -> None:
    """Populates gap-free non-overlapping rests in `bar['rests']` for voice 1 and any active divisi voices."""
    notes = bar.get('notes') or []
    active_voices = sorted({1} | {int(n.get('voice', 1)) for n in notes if not n.get('rest')})
    marked_rests: dict[tuple[int, Fraction], dict] = {}
    rest_cuts: dict[int, set[Fraction]] = {1: set()}
    for rest in src_rests or ():
        tags = {k: rest[k] for k in ('fermata', 'fermata_inverted', 'ornaments', 'articulations',
                                   'mark_placement', 'mark_parentheses')
                if rest.get(k)}
        length = _exp_frac(rest.get('length', 0))
        if length <= 0:
            continue
        onset = _exp_frac(rest['onset'])
        if tags:
            # A sustained note can occupy the main voice while another voice has a marked rest.
            voice = 1
            while (voice, onset) in marked_rests or any(
                    int(n.get('voice', 1)) == voice and n['onset'] < onset + length
                    and n['onset'] + n['length'] > onset for n in notes):
                voice += 1
            if voice not in active_voices:
                active_voices.append(voice)
            marked_rests[voice, onset] = tags
            rest_cuts.setdefault(voice, set()).update((onset, onset + length))
        # A combined gap can change two quarter triplet rests into a single eighth triplet rest.
        if len(active_voices) == 1 and (rest.get('keep_boundary') or _exp_is_triplet_len(length)):
            rest_cuts[1].update((onset, onset + length))
    new_rests: list[dict] = []

    def add_gap(start: Fraction, end: Fraction, voice: int, prev_trip: bool) -> None:
        cuts = sorted(t for t in rest_cuts.get(voice, ()) if start < t < end)
        for stop in cuts + [end]:
            for length in _exp_split_rest_span(stop - start, prev_is_triplet=prev_trip):
                rest = {'onset': start, 'length': length, 'voice': voice}
                if (voice, start) in marked_rests:
                    rest.update(marked_rests[voice, start])
                new_rests.append(rest)
                start += length
                prev_trip = _exp_is_triplet_len(length)

    for v in active_voices:
        v_notes = sorted(
            (n for n in notes if not n.get('rest') and int(n.get('voice', 1)) == v),
            key=lambda n: _exp_frac(n['onset']),
        )
        pos = Fraction(0)
        prev_trip = False
        for n in v_notes:
            n_on = _exp_frac(n['onset'])
            n_len = _exp_frac(n['length'])
            if n_on > pos:
                add_gap(pos, n_on, v, prev_trip)
            pos = max(pos, n_on + n_len)
            prev_trip = _exp_is_triplet_len(n_len)
        if pos < target_dur:
            add_gap(pos, target_dur, v, prev_trip)
    bar['rests'] = new_rests
    bar.pop('pad_length', None)
    bar.pop('pad_to', None)


def _reconcile_exploded_part(part_bars: list[dict], bar_durs: list[Fraction],
                             clear_unmatched_slurs: bool = True) -> None:
    """Pairs intra-bar and cross-bar ties 1-to-1 per monophonic sub-voice and cleans orphaned slurs."""
    voices = sorted({
        int(n.get('voice', 1))
        for bar in part_bars
        for n in bar.get('notes', ())
        if not n.get('rest')
    })
    for voice in voices:
        per_bar_notes = [
            sorted(
                (n for n in bar.get('notes', ()) if not n.get('rest') and int(n.get('voice', 1)) == voice),
                key=lambda n: (_exp_frac(n['onset']), -int(n['midi'])),
            )
            for bar in part_bars
        ]
        per_bar_rests = [
            [r for r in bar.get('rests', ()) if int(r.get('voice', 1)) == voice and _exp_frac(r.get('length', 0)) > 0]
            for bar in part_bars
        ]
        matched_starts: set[int] = set()
        matched_stops: set[int] = set()
        for b_idx, v_notes in enumerate(per_bar_notes):
            if not v_notes:
                continue
            b_dur = bar_durs[b_idx]
            v_rests = per_bar_rests[b_idx]
            for n1 in v_notes:
                end1 = _exp_frac(n1['onset']) + _exp_frac(n1['length'])
                if not (n1.get('tie_start') or False):
                    continue
                # Intra-bar tie match at exact end1 with no intervening rest.
                cands = [
                    n2 for n2 in v_notes
                    if n2 is not n1 and id(n2) not in matched_stops
                    and int(n2['midi']) == int(n1['midi'])
                    and _exp_frac(n2['onset']) == end1
                ]
                if not cands and end1 == b_dur and b_idx + 1 < len(per_bar_notes) and not any(
                    _exp_frac(r['onset']) >= end1 for r in v_rests
                ):
                    cands = [
                        n2 for n2 in per_bar_notes[b_idx + 1]
                        if id(n2) not in matched_stops
                        and int(n2['midi']) == int(n1['midi'])
                        and _exp_frac(n2['onset']) == 0
                    ]
                if cands:
                    target = next((c for c in cands if c.get('tie_stop')), cands[0])
                    target['tie_stop'] = True
                    matched_starts.add(id(n1))
                    matched_stops.add(id(target))
        for v_notes in per_bar_notes:
            for n in v_notes:
                if n.get('tie_start') and id(n) not in matched_starts:
                    n['tie_start'] = False
                if n.get('tie_stop') and id(n) not in matched_stops:
                    n['tie_stop'] = False

        if clear_unmatched_slurs:
            open_stack: list[dict] = []
            for v_notes in per_bar_notes:
                for n in v_notes:
                    had_open = len(open_stack) > 0
                    if n.get('slur_stop'):
                        if had_open:
                            open_stack.pop()
                        else:
                            n['slur_stop'] = False
                    if n.get('slur_start'):
                        open_stack.append(n)
            for orphan in open_stack:
                orphan['slur_start'] = False


def _split_staff_bars(
    src_bars: list[dict],
    num_parts: int,
    bar_durs: list[Fraction],
    bar_meters: list[tuple | None],
    bar_has_time: list[bool],
    sync_repeats: list[dict],
) -> list[list[dict]]:
    """Splits one staff's bars into `num_parts` vocal parts, each with gap-free monophonic sub-voices."""
    total_bars = len(src_bars)
    out_parts: list[list[dict]] = [[] for _ in range(num_parts)]

    # Staff-wide mean MIDI per voice ID helps rank explicit 3- and 4-voice encodings consistently.
    staff_voice_pitches: dict[int, list[int]] = {}
    for sb in src_bars:
        for n in sb.get('notes', ()):
            if not n.get('rest') and _exp_frac(n.get('length', 0)) > 0:
                staff_voice_pitches.setdefault(int(n.get('voice', 1)), []).append(int(n['midi']))
    staff_voice_Order = sorted(
        staff_voice_pitches,
        key=lambda v: (-sum(staff_voice_pitches[v]) / max(1, len(staff_voice_pitches[v])), v),
    )
    staff_v_rank = {v: idx for idx, v in enumerate(staff_voice_Order)}

    # Active cross-bar ties: midi -> [(part_slot, sub_voice), ...]
    cross_bar_ties: dict[int, list[tuple[int, int]]] = {}

    hairpin_routes: dict[int, tuple[int, int]] = {}
    for b_idx, src_bar in enumerate(src_bars):
        target_dur = bar_durs[b_idx]
        clef = str(src_bar.get('clef', 'G'))
        key = int(src_bar.get('key', 0))
        raw_notes = [
            _copy_note_dict(n)
            for n in src_bar.get('notes', ())
            if not n.get('rest') and _exp_frac(n.get('length', 0)) > 0
        ]
        raw_rests = list(src_bar.get('rests') or [])
        raw_rests.extend(n for n in src_bar.get('notes', ()) if n.get('rest'))
        raw_graces = [dict(g, onset=_exp_frac(g.get('onset', 0))) for g in (src_bar.get('graces') or ())]

        part_bar_notes: list[list[dict]] = [[] for _ in range(num_parts)]
        part_bar_graces: list[list[dict]] = [[] for _ in range(num_parts)]
        free_until: dict[tuple[int, int], Fraction] = {}
        last_pitch: dict[tuple[int, int], int] = {}
        intra_ties: dict[tuple[Fraction, int], list[tuple[int, int]]] = {
            (Fraction(0), midi_k): list(targets)
            for midi_k, targets in cross_bar_ties.items()
        }
        grace_routes: dict[tuple[int, Fraction], tuple[int, int]] = {}

        bar_v_pitches: dict[int, list[int]] = {}
        for n in raw_notes:
            bar_v_pitches.setdefault(n['voice'], []).append(n['midi'])
        bar_voices_ordered = sorted(
            bar_v_pitches,
            key=lambda v: (
                -sum(bar_v_pitches[v]) / max(1, len(bar_v_pitches[v])),
                staff_v_rank.get(v, v),
            ),
        )
        bar_v_rank = {v: idx for idx, v in enumerate(bar_voices_ordered)}

        for onset in sorted({n['onset'] for n in raw_notes}):
            col = sorted(
                (n for n in raw_notes if n['onset'] == onset),
                key=lambda n: (-n['midi'], n['voice']),
            )
            min_col_len = min(n['length'] for n in col)

            # 1. Lock incoming tied notes to their originating (part_slot, sub_voice) whenever free.
            locked: dict[int, tuple[int, int]] = {}
            claimed_streams: set[tuple[int, int]] = set()
            for n in col:
                if not n.get('tie_stop'):
                    continue
                t_list = intra_ties.get((onset, n['midi']))
                if not t_list:
                    continue
                chosen_idx = next(
                    (idx for idx, st in enumerate(t_list)
                     if st not in claimed_streams and free_until.get(st, Fraction(0)) <= onset),
                    None,
                )
                if chosen_idx is not None:
                    st = t_list.pop(chosen_idx)
                    locked[id(n)] = st
                    claimed_streams.add(st)

            unlocked = [n for n in col if id(n) not in locked]
            assigned_part: dict[int, int] = {nid: st[0] for nid, st in locked.items()}

            if unlocked:
                if num_parts == 1:
                    for n in unlocked:
                        assigned_part[id(n)] = 0
                elif num_parts == 2:
                    p0_sust = [
                        last_pitch[(0, sv)]
                        for (ps, sv), f_end in free_until.items()
                        if ps == 0 and f_end > onset and (0, sv) in last_pitch
                    ]
                    p1_sust = [
                        last_pitch[(1, sv)]
                        for (ps, sv), f_end in free_until.items()
                        if ps == 1 and f_end > onset and (1, sv) in last_pitch
                    ]
                    p0_has_lock = any(ps == 0 for ps, _ in locked.values())
                    p1_has_lock = any(ps == 1 for ps, _ in locked.values())

                    if len(bar_voices_ordered) >= 3:
                        if len(bar_voices_ordered) >= 4:
                            p0_vs = set(bar_voices_ordered[:2])
                        else:
                            v_hi, v_mid, v_lo = bar_voices_ordered
                            m_hi = sum(bar_v_pitches[v_hi]) / len(bar_v_pitches[v_hi])
                            m_mid = sum(bar_v_pitches[v_mid]) / len(bar_v_pitches[v_mid])
                            m_lo = sum(bar_v_pitches[v_lo]) / len(bar_v_pitches[v_lo])
                            if clef == 'F':
                                mid_to_p1 = abs((m_mid - m_lo) - 12.0) <= 1.5 or (m_hi - m_mid) >= (m_mid - m_lo)
                            else:
                                mid_to_p1 = (m_hi - m_mid) > (m_mid - m_lo) + 1.0
                            p0_vs = {v_hi} if mid_to_p1 else {v_hi, v_mid}
                        for n in unlocked:
                            assigned_part[id(n)] = 0 if n['voice'] in p0_vs else 1
                    else:
                        v1_col = [n for n in col if n['voice'] == 1]
                        v2_col = [n for n in col if n['voice'] != 1]
                        if v1_col and v2_col:
                            # Fix 3-whole-note bass octave chords split 2+1 by stemless column heuristics.
                            if (clef == 'F' and len(col) == 3 and len(v1_col) == 2 and len(v2_col) == 1
                                    and not locked and all(n['length'] >= Fraction(4) for n in col)):
                                hi, mid, lo = col
                                if (mid['midi'] - lo['midi'] == 12) or (hi['midi'] - mid['midi'] > mid['midi'] - lo['midi'] + 3):
                                    assigned_part[id(hi)] = 0
                                    assigned_part[id(mid)] = 1
                                    assigned_part[id(lo)] = 1
                                else:
                                    for n in unlocked:
                                        assigned_part[id(n)] = 0 if n['voice'] == 1 else 1
                            else:
                                for n in unlocked:
                                    assigned_part[id(n)] = 0 if n['voice'] == 1 else 1
                        elif v2_col:
                            if p1_sust and not p0_sust and not p0_has_lock and min(n['midi'] for n in unlocked) > max(p1_sust):
                                for n in unlocked:
                                    assigned_part[id(n)] = 0
                            else:
                                for n in unlocked:
                                    assigned_part[id(n)] = 1
                        else:
                            # Only voice 1 notes exist at this onset.
                            v2_rest_overlaps = any(
                                int(r.get('voice', 1)) == 2
                                and _exp_frac(r.get('length', 0)) > 0
                                and _exp_frac(r.get('onset', 0)) < onset + min_col_len
                                and onset < _exp_frac(r.get('onset', 0)) + _exp_frac(r['length'])
                                for r in raw_rests
                            )
                            v2_note_overlaps = any(
                                n['voice'] != 1
                                and n['onset'] < onset + min_col_len
                                and onset < n['onset'] + n['length']
                                for n in raw_notes
                            )
                            v2_busy = bool(p1_sust) or p1_has_lock or v2_rest_overlaps or v2_note_overlaps
                            if p0_sust and not v2_busy and max(n['midi'] for n in unlocked) <= min(p0_sust):
                                for n in unlocked:
                                    assigned_part[id(n)] = 1
                            elif v2_busy or len(col) == 1:
                                for n in unlocked:
                                    assigned_part[id(n)] = 0
                            else:
                                # Shared-stem homorhythmic chord across Upper and Lower parts.
                                shared_slur_start = any(n.get('slur_start') for n in col)
                                shared_slur_stop = any(n.get('slur_stop') for n in col)
                                shared_fermata = any(n.get('fermata') for n in col)
                                if len(col) == 2:
                                    want_p0 = {id(col[0])}
                                elif len(col) == 3:
                                    hi, mid, lo = col
                                    if clef == 'F':
                                        if (mid['midi'] - lo['midi'] == 12) or (hi['midi'] - mid['midi'] >= mid['midi'] - lo['midi']):
                                            want_p0 = {id(hi)}
                                        else:
                                            want_p0 = {id(hi), id(mid)}
                                    else:
                                        if (hi['midi'] - mid['midi'] == 12) or (mid['midi'] - lo['midi'] >= hi['midi'] - mid['midi']):
                                            want_p0 = {id(hi), id(mid)}
                                        else:
                                            want_p0 = {id(hi)}
                                else:
                                    cut = (len(col) + 1) // 2
                                    want_p0 = {id(n) for n in col[:cut]}
                                for n in unlocked:
                                    assigned_part[id(n)] = 0 if id(n) in want_p0 else 1
                                for target_ps in (0, 1):
                                    ps_top = next((n for n in col if assigned_part.get(id(n)) == target_ps), None)
                                    if ps_top is not None:
                                        if shared_slur_start:
                                            ps_top['slur_start'] = True
                                        if shared_slur_stop:
                                            ps_top['slur_stop'] = True
                                        if shared_fermata:
                                            ps_top['fermata'] = True
                                            if any(n.get('fermata_inverted') for n in col):
                                                ps_top['fermata_inverted'] = True
                else:
                    # 1-staff 3- or 4-voice explosion into `num_parts` independent parts.
                    used_ps_here = {ps for ps, _ in locked.values()}
                    same_voice_chord = len({n['voice'] for n in col}) == 1 and len(col) > 1
                    for n in unlocked:
                        pref = min(num_parts - 1, bar_v_rank.get(n['voice'], 0))
                        if not same_voice_chord and pref not in used_ps_here and free_until.get((pref, 1), Fraction(0)) <= onset:
                            chosen_ps = pref
                        else:
                            free_cands = [
                                ps for ps in range(num_parts)
                                if ps not in used_ps_here and free_until.get((ps, 1), Fraction(0)) <= onset
                            ]
                            if free_cands:
                                chosen_ps = free_cands[0] if same_voice_chord else min(free_cands, key=lambda ps: abs(ps - pref))
                            else:
                                chosen_ps = pref
                        assigned_part[id(n)] = chosen_ps
                        used_ps_here.add(chosen_ps)

            # 2. Within each target part_slot, assign strictly non-overlapping monophonic sub-voices (1, 2, ...).
            for ps in range(num_parts):
                ps_notes = [n for n in col if assigned_part.get(id(n)) == ps]
                if not ps_notes:
                    continue
                reserved_svs = {locked[id(n)][1] for n in ps_notes if id(n) in locked}
                top_lyr: list[tuple[int, str, str]] = []
                for n in ps_notes:
                    pl = _note_lyrics_payload(n)
                    if pl and not top_lyr:
                        top_lyr = pl
                for n in ps_notes:
                    orig_v = n['voice']
                    if id(n) in locked:
                        sv = locked[id(n)][1]
                    else:
                        if num_parts == 1 and len(bar_voices_ordered) >= 2 and len(ps_notes) == 1:
                            pref_sv = bar_v_rank.get(orig_v, 0) + 1
                            if pref_sv not in reserved_svs and free_until.get((ps, pref_sv), Fraction(0)) <= onset:
                                sv = pref_sv
                            else:
                                sv = 1
                                while sv in reserved_svs or free_until.get((ps, sv), Fraction(0)) > onset:
                                    sv += 1
                        else:
                            sv = 1
                            while sv in reserved_svs or free_until.get((ps, sv), Fraction(0)) > onset:
                                sv += 1
                        reserved_svs.add(sv)
                    n['voice'] = sv
                    free_until[(ps, sv)] = onset + n['length']
                    last_pitch[(ps, sv)] = n['midi']
                    if (orig_v, onset) not in grace_routes:
                        grace_routes[(orig_v, onset)] = (ps, sv)
                    if n.get('tie_start'):
                        intra_ties.setdefault((onset + n['length'], n['midi']), []).append((ps, sv))
                    part_bar_notes[ps].append(n)

                # Keep lyrics on sub-voice 1 of the part when a chord splits into voice 1 + voice 2.
                v1_at_on = next((n for n in ps_notes if n['voice'] == 1), None)
                if top_lyr and v1_at_on is not None and not _note_lyrics_payload(v1_at_on):
                    _set_note_lyrics_payload(v1_at_on, top_lyr)
                for n in ps_notes:
                    if n['voice'] >= 2:
                        _set_note_lyrics_payload(n, [])

        # Normalize bars where a part only ended up using sub-voice >= 2 with no incoming/outgoing voice-2 ties
        # and voice 1 completely silent in this bar.
        for ps in range(num_parts):
            p_notes = part_bar_notes[ps]
            if p_notes and all(n['voice'] >= 2 for n in p_notes):
                has_v2_tie = any(n.get('tie_stop') or n.get('tie_start') for n in p_notes)
                if not has_v2_tie and len({n['voice'] for n in p_notes}) == 1:
                    old_sv = p_notes[0]['voice']
                    for n in p_notes:
                        n['voice'] = 1
                    for k_gr, val_gr in list(grace_routes.items()):
                        if val_gr == (ps, old_sv):
                            grace_routes[k_gr] = (ps, 1)

        # Route grace notes to their matched (part_slot, sub_voice).
        for g in raw_graces:
            gv = int(g.get('voice', 1))
            gon = g['onset']
            dest = grace_routes.get((gv, gon))
            if g.get('after'):
                dest = next((route for (v, start), route in sorted(grace_routes.items(), reverse=True)
                             if v == gv and start < gon), dest)
            if dest is None:
                dest = next(
                    (val for (rv, ron), val in sorted(grace_routes.items(), key=lambda it: it[0][1])
                     if rv == gv and ron >= gon),
                    (0, 1),
                )
            g_copy = dict(g, voice=dest[1])
            part_bar_graces[dest[0]].append(g_copy)

        # A staff mark follows its anchor once. Keep both ends of a hairpin in the same part and voice.
        part_directions: list[dict[str, list[dict]]] = [{} for _ in range(num_parts)]
        for group in ('dynamics', 'markings'):
            for item in sorted(src_bar.get(group, ()), key=lambda d: d['onset']):
                source_voice = int(item.get('voice', 1))
                onset = _exp_frac(item['onset'])
                fallback = min(num_parts - 1, staff_v_rank.get(source_voice, 0))
                dest = grace_routes.get((source_voice, onset), (fallback, 1))
                number = int(item.get('number', 1))
                if item['mark'] in HAIRPINS:
                    hairpin_routes[number] = dest
                elif item['mark'].endswith('-stop'):
                    dest = hairpin_routes.pop(number, dest)
                part_directions[dest[0]].setdefault(group, []).append(dict(item, voice=dest[1], onset=onset))

        part_rests: list[list[dict]] = [[] for _ in range(num_parts)]
        for rest in raw_rests:
            source_voice = int(rest.get('voice', 1))
            # A silent voice has no pitch rank. Its rest still belongs on the corresponding staff.
            slot = min(num_parts - 1, staff_v_rank.get(source_voice, max(0, source_voice - 1)))
            part_rests[slot].append(rest)

        # Record outgoing cross-bar ties from notes reaching `target_dur` (or end of their sub-voice without trailing gap).
        next_cross_ties: dict[int, list[tuple[int, int]]] = {}
        for ps in range(num_parts):
            for n in part_bar_notes[ps]:
                if n.get('tie_start') and n['onset'] + n['length'] == target_dur:
                    next_cross_ties.setdefault(n['midi'], []).append((ps, n['voice']))
        cross_bar_ties = next_cross_ties

        rep_info = sync_repeats[b_idx]
        for ps in range(num_parts):
            new_bar: dict = {
                'notes': sorted(part_bar_notes[ps], key=lambda n: (n['onset'], n['voice'], -n['midi'])),
                'clef': clef,
                'key': key,
            }
            if bar_has_time[b_idx] and bar_meters[b_idx] is not None:
                new_bar['time'] = bar_meters[b_idx]
            elif src_bar.get('time') is not None:
                new_bar['time'] = src_bar['time']
            if 'system' in src_bar:
                new_bar['system'] = src_bar['system']
            if src_bar.get('bar_style') and not rep_info.get('repeat_backward'):
                new_bar['bar_style'] = src_bar['bar_style']
            if src_bar.get('key_repeat'):
                new_bar['key_repeat'] = True
            if src_bar.get('courtesy_key'):
                preview = dict(src_bar['courtesy_key'])
                if preview.get('key_cancel'):
                    preview['key_cancel'] = list(preview['key_cancel'])
                new_bar['courtesy_key'] = preview
            if src_bar.get('key_cancel'):
                new_bar['key_cancel'] = list(src_bar['key_cancel'])
            if src_bar.get('key_accidentals'):
                new_bar['key_accidentals'] = dict(src_bar['key_accidentals'])
            if 'page' in src_bar:
                new_bar['page'] = src_bar['page']
            new_bar.update(part_directions[ps])
            if part_bar_graces[ps]:
                new_bar['graces'] = part_bar_graces[ps]
            for rk, rv in rep_info.items():
                if rv:
                    new_bar[rk] = rv
            _fill_bar_rests(new_bar, target_dur, src_rests=part_rests[ps])
            out_parts[ps].append(new_bar)

    return out_parts


def explode_voices(
    parts: list[list[dict]],
    names: dict[int, str] | None = None,
) -> tuple[list[list[dict]], dict[int, str]]:
    """Explodes closed-score vocal staves and divisi chords into independent playable vocal parts.

    - 2-staff closed vocal systems (`G` + `F` or `G` + `G8vb`, plus optional `Ison`) split into
      `Soprano`, `Alto`, `Tenor`, `Bass` (`+ Ison`), keeping temporary 3- and 4-note divisi chords
      as clean gap-free monophonic secondary voices (`voice=2`) on their respective vocal part.
    - 2-staff `G8vb` + `F` (TTBB) splits into `Tenor I`, `Tenor II`, `Bass I`, `Bass II`;
      2-staff `G` + `G` (SSAA) splits into `Soprano I`, `Soprano II`, `Alto I`, `Alto II`.
    - 3-staff `G` + `G8vb`/`C` + `F` splits the closed treble staff into `Soprano` & `Alto` while
      preserving `Tenor` & `Bass` (with single-staff divisi cleanly separated into `voice=1, 2`).
    - 1-staff multi-voice scores split into `Melody` / `Harmony` or `Voice 1 .. Voice K`.
    - Already-open 4-staff SATB scores stay 4 parts (`Soprano`, `Alto`, `Tenor`, `Bass`) while
      splitting any single-staff divisi chords cleanly into monophonic `voice=1, 2`.
    - Propagates onset-aligned shared lyrics to every singing vocal part (excluding `Ison`) and
      pads every active bar timeline with exact gap-free rests.
    """
    if not parts:
        return [], {}

    raw_names = dict(names or {})
    non_empty = [bars if bars else [{'notes': [], 'clef': 'G', 'key': 0}] for bars in parts]
    total_bars = max(len(bars) for bars in non_empty)
    padded: list[list[dict]] = []
    for bars in non_empty:
        last = bars[-1] if bars else {'clef': 'G', 'key': 0}
        padded.append(list(bars) + [
            {'notes': [], 'clef': last.get('clef', 'G'), 'key': last.get('key', 0)}
            for _ in range(total_bars - len(bars))
        ])

    # Synchronize per-bar reference durations, time signatures, and repeat markers across all staves.
    init_time = None
    for b_idx in range(total_bars):
        cands0 = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        if cands0:
            ends0 = [
                _exp_frac(item.get('onset', 0)) + _exp_frac(item.get('length', 0))
                for part in padded
                for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
                if _exp_frac(item.get('length', 0)) > 0
            ]
            if ends0:
                ref0 = max(ends0)
                init_time = next((t for t in cands0 if _exp_meter_beats(t) == ref0), cands0[0])
            else:
                init_time = cands0[0]
            break

    bar_durs: list[Fraction] = []
    bar_meters: list[tuple | None] = []
    bar_has_time: list[bool] = []
    sync_repeats: list[dict] = []
    cur_meter = init_time
    for b_idx in range(total_bars):
        ends = [
            _exp_frac(item.get('onset', 0)) + _exp_frac(item.get('length', 0))
            for part in padded
            for item in list(part[b_idx].get('notes', [])) + list(part[b_idx].get('rests', []))
            if _exp_frac(item.get('length', 0)) > 0
        ]
        for part in padded:
            for pk in ('pad_length', 'pad_to'):
                if part[b_idx].get(pk) and _exp_frac(part[b_idx][pk]) > 0:
                    ends.append(_exp_frac(part[b_idx][pk]))
        cands = [part[b_idx]['time'] for part in padded if part[b_idx].get('time') is not None]
        bar_has_time.append(bool(cands))
        if cands:
            if ends:
                ref_dur = max(ends)
                cur_meter = next((t for t in cands if _exp_meter_beats(t) == ref_dur), cands[0])
            else:
                cur_meter = cands[0]
        bar_meters.append(cur_meter)
        bar_durs.append(max(ends) if ends else _exp_meter_beats(cur_meter))
        rep_d: dict = {}
        if any(part[b_idx].get('repeat_forward') for part in padded):
            rep_d['repeat_forward'] = True
        if any(part[b_idx].get('repeat_backward') for part in padded):
            rep_d['repeat_backward'] = True
        for ek in ('ending_start', 'ending_stop', 'ending_num'):
            eval_v = next((part[b_idx][ek] for part in padded if part[b_idx].get(ek)), None)
            if eval_v is not None:
                rep_d[ek] = eval_v
        sync_repeats.append(rep_d)

    def _staff_clef(p_idx: int) -> str:
        clefs_p = [str(b.get('clef', 'G')) for b in padded[p_idx] if b.get('clef')]
        return Counter(clefs_p).most_common(1)[0][0] if clefs_p else 'G'

    def _custom_name(p_idx: int, fallback: str) -> str:
        nm = raw_names.get(p_idx, '').strip()
        if nm and not re.fullmatch(r'Staff\s+\d+', nm):
            return nm
        return fallback

    non_ison = [i for i in range(len(padded)) if raw_names.get(i) != 'Ison']
    has_ison = len(non_ison) < len(padded)
    w_count = len(non_ison)

    plan_by_src: dict[int, list[str]] = {}
    if w_count == 1:
        s0 = non_ison[0]
        bars0 = padded[s0]
        used_vs = {
            int(it.get('voice', 1))
            for b in bars0
            for it in (*b.get('notes', ()), *b.get('rests', ()))
            if _exp_frac(it.get('length', 0)) > 0
        }
        max_sim = 1
        for b in bars0:
            p_ns = [n for n in b.get('notes', ()) if not n.get('rest') and _exp_frac(n.get('length', 0)) > 0]
            for n in p_ns:
                on = _exp_frac(n['onset'])
                sim = sum(
                    1 for m in p_ns
                    if _exp_frac(m['onset']) <= on < _exp_frac(m['onset']) + _exp_frac(m['length'])
                )
                if sim > max_sim:
                    max_sim = sim
        k_streams = max(len(used_vs), min(4, max_sim), 1)
        if k_streams == 1:
            plan_by_src[s0] = [_custom_name(s0, 'Melody')]
        elif k_streams == 2:
            if has_ison or raw_names.get(s0) == 'Melody':
                plan_by_src[s0] = ['Melody', 'Harmony']
            else:
                plan_by_src[s0] = ['Voice 1', 'Voice 2']
        else:
            plan_by_src[s0] = [f'Voice {idx + 1}' for idx in range(k_streams)]
    elif w_count == 2:
        s0, s1 = non_ison
        c0, c1 = _staff_clef(s0), _staff_clef(s1)
        if c0 == 'G8vb' and c1 == 'F':
            plan_by_src[s0] = ['Tenor I', 'Tenor II']
            plan_by_src[s1] = ['Bass I', 'Bass II']
        elif c0 == 'G' and c1 == 'G':
            plan_by_src[s0] = ['Soprano I', 'Soprano II']
            plan_by_src[s1] = ['Alto I', 'Alto II']
        elif c0 == 'F' and c1 == 'F':
            plan_by_src[s0] = ['Tenor', 'Baritone']
            plan_by_src[s1] = ['Bass I', 'Bass II']
        else:
            plan_by_src[s0] = ['Soprano', 'Alto']
            plan_by_src[s1] = ['Tenor', 'Bass']
    elif w_count == 3:
        s0, s1, s2 = non_ison
        c0, c1, c2 = _staff_clef(s0), _staff_clef(s1), _staff_clef(s2)
        if c0 == 'G' and c1 in ('G8vb', 'C', 'F') and c2 == 'F':
            plan_by_src[s0] = ['Soprano', 'Alto']
            plan_by_src[s1] = [_custom_name(s1, 'Tenor')]
            plan_by_src[s2] = [_custom_name(s2, 'Bass')]
        elif c0 == 'G' and c1 == 'G' and c2 in ('F', 'G8vb'):
            plan_by_src[s0] = [_custom_name(s0, 'Soprano')]
            plan_by_src[s1] = [_custom_name(s1, 'Alto')]
            plan_by_src[s2] = ['Tenor', 'Bass']
        else:
            defaults3 = ['Soprano I', 'Soprano II', 'Alto'] if (c0 == c1 == c2 == 'G') else ['Voice 1', 'Voice 2', 'Voice 3']
            for idx_s, s_i in enumerate(non_ison):
                plan_by_src[s_i] = [_custom_name(s_i, defaults3[idx_s])]
    else:
        satb_defaults = ['Soprano', 'Alto', 'Tenor', 'Bass']
        for idx_s, s_i in enumerate(non_ison):
            fb = satb_defaults[idx_s] if w_count == 4 else f'Voice {idx_s + 1}'
            plan_by_src[s_i] = [_custom_name(s_i, fb)]

    out_parts: list[list[dict]] = []
    out_names: dict[int, str] = {}
    src_groups: list[list[int]] = []
    vocal_indices: list[int] = []

    for src_i in range(len(padded)):
        if raw_names.get(src_i) == 'Ison':
            ison_bars = _split_staff_bars(
                padded[src_i], 1, bar_durs, bar_meters, bar_has_time, sync_repeats,
            )[0]
            _reconcile_exploded_part(ison_bars, bar_durs, clear_unmatched_slurs=False)
            p_out_idx = len(out_parts)
            out_parts.append(ison_bars)
            out_names[p_out_idx] = 'Ison'
            continue
        target_labels = plan_by_src[src_i]
        split_list = _split_staff_bars(
            padded[src_i], len(target_labels), bar_durs, bar_meters, bar_has_time, sync_repeats,
        )
        grp_indices: list[int] = []
        for lbl, p_bars in zip(target_labels, split_list):
            _reconcile_exploded_part(p_bars, bar_durs, clear_unmatched_slurs=(len(target_labels) > 1))
            p_out_idx = len(out_parts)
            out_parts.append(p_bars)
            out_names[p_out_idx] = lbl
            grp_indices.append(p_out_idx)
            vocal_indices.append(p_out_idx)
        src_groups.append(grp_indices)

    # Propagate shared onset-aligned vocal lyrics:
    # 1) Between sibling parts exploded from the same closed staff when a sibling lacks lyrics in that bar.
    for grp in src_groups:
        if len(grp) < 2:
            continue
        for b_idx in range(total_bars):
            grp_lyr_by_on: dict[Fraction, list[tuple[int, str, str]]] = {}
            for p_i in grp:
                for n in out_parts[p_i][b_idx]['notes']:
                    if n['voice'] == 1:
                        pl = _note_lyrics_payload(n)
                        if pl and n['onset'] not in grp_lyr_by_on:
                            grp_lyr_by_on[n['onset']] = pl
            if not grp_lyr_by_on:
                continue
            for p_i in grp:
                b_notes_v1 = [n for n in out_parts[p_i][b_idx]['notes'] if n['voice'] == 1]
                if any(_note_lyrics_payload(n) for n in b_notes_v1):
                    continue
                for n in b_notes_v1:
                    if not n.get('tie_stop') and n['onset'] in grp_lyr_by_on:
                        _set_note_lyrics_payload(n, grp_lyr_by_on[n['onset']])

    # 2) Across vocal staves in bars where only one staff carries shared closed-score lyrics.
    if len(vocal_indices) >= 2:
        for b_idx in range(total_bars):
            global_lyr_by_on: dict[Fraction, list[tuple[int, str, str]]] = {}
            for p_i in vocal_indices:
                for n in out_parts[p_i][b_idx]['notes']:
                    if n['voice'] == 1:
                        pl = _note_lyrics_payload(n)
                        if pl and n['onset'] not in global_lyr_by_on:
                            global_lyr_by_on[n['onset']] = pl
            if not global_lyr_by_on:
                continue
            for p_i in vocal_indices:
                b_notes_v1 = [n for n in out_parts[p_i][b_idx]['notes'] if n['voice'] == 1]
                if any(_note_lyrics_payload(n) for n in b_notes_v1):
                    continue
                for n in b_notes_v1:
                    if not n.get('tie_stop') and n['onset'] in global_lyr_by_on:
                        _set_note_lyrics_payload(n, global_lyr_by_on[n['onset']])

    return out_parts, out_names

